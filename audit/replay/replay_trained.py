"""Replay trained policies and measure delivered work, filtered drive and per-step violations.

What it does
------------
For each run in a manifest, the script
  1. reads the configuration file named in the manifest (the file in the repository's config/ folder;
     make_manifest.py explains why the config.yaml saved with the run is not used),
  2. reads run_state.pt for the ceilings and worker types the policy was trained against,
  3. builds the environment with the same call as scripts/train.py,
  4. builds the agent with create_agent() from scripts/train.py and loads the final weights,
  5. runs episodes with actions sampled from the policy, as in training,
  6. records, per step and per worker: the intended task, the executed task, and per muscle the
     target load, the nominal drive, the filtered drive, the activation and the fatigue.

Each run is replayed under three conditions:
  on        the safety filter on;
  off       the safety filter off;
  on_rule2  the safety filter on, with design rule 2 of the paper: when the filter sets the drive
            of any muscle of a worker to zero, the worker is switched to rest for that step.
The condition that matches the training setting is marked "as_trained".

The reward under design rule 1 (pay for delivered work) is computed for every condition as a
second score of the same steps: the load term U is replaced by the sum over muscles of
min(activation, target load). No policy is retrained.

Runs that were trained under a design rule (configuration section "design_rules", runs of 4 Dec 2026)
are replayed in the same way and with the same released environment: rule 2 is applied here, outside
the environment, and rule 1 is the second score. For such a run, "as_trained" marks the condition of
its training: "on_rule2" if it was trained with the filter on and blocked_rest: true, otherwise its
filter setting. If it was trained with reward_load: delivered, its training reward is the column
reward_delivered_rule, not the column reward.
In the as-trained condition of such a run, the script also steps a second environment that is built
with the run's own design rules, as scripts/train.py builds it, and gives it the actions that the
policy chose. It stops if the state, the executed task or the reward of that environment differs
from the values computed here.

A manifest row can also name a fixed rule instead of a trained policy:
  method "rule:<task>:<margin>"  rest when the fatigue of some muscle is above its ceiling minus
                                 the margin, and the task otherwise (the threshold rules of the paper);
  method "const:<task>"          the same task at every step.
For these rows the checkpoint and run_state columns hold "-" and the ceilings come from the configuration.

Checks made at every step
-------------------------
  - The drive computed here gives the same next state as the environment (difference below 1e-9).
  - The reward computed here equals the reward returned by the environment.
  - The count of clipped muscles equals the count reported by the environment.
  - The violation flag computed here equals the one reported by the environment.
  - For a run trained under a design rule, in its as-trained condition: the environment with the rule
    built in gives the same state (difference below 1e-9), the same executed task, the same count of
    rule 2 switches, and the same reward (difference below 1e-9) as the released environment with the
    rule applied here.
The script stops with an error if a check fails.

Usage
-----
    python -I replay_trained.py <code root> <manifest.tsv> <out dir> <episodes> [<shard> <n shards>]

Manifest columns (tab separated, with header):
    group  name  seed  method  config  checkpoint  run_state

Writes <out dir>/episodes_<shard>.csv and <out dir>/traces/<group>__<name>__seed<k>__filter_<condition>.npz
(the full per-step record of the first episode of each run and condition).
"""
import csv
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

if len(sys.argv) < 5:
    sys.exit(__doc__)
ROOT = os.path.abspath(sys.argv[1])
MANIFEST = os.path.abspath(sys.argv[2])
OUT = os.path.abspath(sys.argv[3])
N_EPISODES = int(sys.argv[4])
SHARD = int(sys.argv[5]) if len(sys.argv) > 5 else 0
N_SHARDS = int(sys.argv[6]) if len(sys.argv) > 6 else 1
BASE_SEED = 20261203

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
torch.set_num_threads(1)

from hcmarl.envs.pettingzoo_wrapper import WarehousePettingZoo  # noqa: E402
from hcmarl.envs.reward_functions import disagreement_utility  # noqa: E402
from hcmarl.nswf_allocator import NSWF_EPSILON  # noqa: E402
import train as train_mod  # noqa: E402  (scripts/train.py; importing it runs no training)

# numpy.scalar is needed for the MAPPO-Lag checkpoints of the new runs, which store the PID state as numpy numbers
SAFE = [np.dtype, np.ndarray, np._core.multiarray._reconstruct, np._core.multiarray.scalar] + [
    type(np.dtype(t)) for t in ("uint32", "int64", "float64", "float32", "uint64", "int32", "bool")]


def safe_load(path):
    """Load a .pt file without running pickled code."""
    with torch.serialization.safe_globals(SAFE):
        return torch.load(path, map_location="cpu", weights_only=True)


def design_rules_of(cfg):
    """(reward_load, blocked_rest) of the training of a run. ("nominal", False) without the section."""
    dr = cfg.get("design_rules", {}) or {}
    return str(dr.get("reward_load", "nominal")), bool(dr.get("blocked_rest", False))


def build(method, cfg, run_state, filter_mode, with_rules=False):
    """Environment and agent, built as in scripts/train.py train().

    with_rules=False: the released environment (the design rules are applied by this script).
    with_rules=True: the environment with the run's own design rules, as in its training.
    """
    env_cfg = cfg.get("environment", {})
    n_workers = env_cfg.get("n_workers", 6)
    max_steps = env_cfg.get("max_steps", 480)
    is_rule = method.startswith(("rule:", "const:"))
    theta_max = dict(env_cfg["theta_max"]) if is_rule else run_state["theta_max"]
    action_mode = cfg.get("action_mode", "discrete")
    if action_mode != "discrete":
        raise RuntimeError("this script replays the discrete action mode only")
    override = None
    mg = env_cfg.get("muscle_groups")
    if mg:
        override = {m: {k: v for k, v in p.items() if k in ("F", "R", "r")} for m, p in mg.items()}
    ec = cfg.get("ecbf", {})
    n_types = 0 if is_rule else int(run_state.get("n_types", 0) or 0)
    wta = None if is_rule else (
        {int(k): int(v) for k, v in (run_state.get("worker_type_assignments") or {}).items()} or None)
    nswf_cfg = cfg.get("nswf", {})
    use_nswf = bool(nswf_cfg.get("enabled", True))
    disagreement = cfg.get("disagreement", {}).get("type", "divergent")
    env = WarehousePettingZoo(
        n_workers=n_workers, max_steps=max_steps, theta_max=theta_max, ecbf_mode=filter_mode,
        action_mode="discrete", disagreement_type=disagreement, muscle_params_override=override,
        ecbf_alpha1=ec.get("alpha1", 0.05), ecbf_alpha2=ec.get("alpha2", 0.05), ecbf_alpha3=ec.get("alpha3", 0.1),
        n_types=n_types, worker_type_assignments=wta,
        **(dict(zip(("reward_load", "blocked_rest"), design_rules_of(cfg))) if with_rules else {}))
    if is_rule:
        agent = RuleAgent(env, method)
    else:
        agent = train_mod.create_agent(method, env.obs_dim, env.global_obs_dim, env.n_tasks, n_workers, cfg, "cpu",
                                       action_mode="discrete", n_muscles=env.n_muscles, use_nswf=use_nswf)
    trained_filter = "on" if ec.get("enabled", True) else "off"
    return env, agent, trained_filter, disagreement


class RuleAgent:
    """A fixed rule. It reads the fatigue of each worker from the environment."""

    def __init__(self, env, spec):
        parts = spec.split(":")
        self.env = env
        self.task = env.task_names.index(parts[1])
        self.rest = env.task_names.index("rest")
        self.margin = float(parts[2]) if parts[0] == "rule" else None

    def get_actions(self, obs, global_state=None):
        acts = {}
        for a in self.env.agents:
            w = int(a.split("_")[1])
            st, theta = self.env.states[w], self.env.theta_max_per_worker[w]
            over = self.margin is not None and any(
                st[m]["MF"] > theta[m] - self.margin for m in self.env.muscle_names)
            acts[a] = self.rest if over else self.task
        return (acts,)


def load_weights(agent, method, path):
    """Load the trained networks. Optimizer states are not needed for a replay."""
    ck = safe_load(path)
    if method == "hcmarl":
        agent.mappo.actor.load_state_dict(ck["mappo_actor"])
        agent.mappo.critic.load_state_dict(ck["mappo_critic"])
    elif method == "happo":
        if len(ck["actors"]) != len(agent.actors):
            raise RuntimeError("HAPPO checkpoint has a different number of actors")
        for a, sd in zip(agent.actors, ck["actors"]):
            a.load_state_dict(sd)
        agent.critic.load_state_dict(ck["critic"])
    else:
        agent.actor.load_state_dict(ck["actor"])
        agent.critic.load_state_dict(ck["critic"])
        if method == "mappo_lag":
            agent.cost_critic.load_state_dict(ck["cost_critic"])


class SampleTap:
    """Records the action batch that the shared actor sampled (the intended actions)."""

    def __init__(self, actor):
        self.actor, self.last = actor, None
        self._orig = actor.get_action
        actor.get_action = self._call

    def _call(self, obs):
        out = self._orig(obs)
        self.last = out[0].detach().cpu().numpy().copy()
        return out


def filtered_drive(env, w, task_name):
    """Nominal and filtered drive of every muscle of worker w, from the state before the step.

    Same arithmetic as WarehousePettingZoo._integrate.
    """
    demands = env.task_mgr.get_demand_vector(task_name)
    c_nom, c_fil, r_eff_all = [], [], []
    for mi, m in enumerate(env.muscle_names):
        p = env.muscle_params[m]
        F, R_base, r = p["F"], p["R"], p["r"]
        TL = demands[mi]
        s = env.states[w][m]
        MA, MF = s["MA"], s["MF"]
        C_nominal = 1.0 * max(TL - MA, 0.0) if TL > 0 else 0.0
        R_eff = R_base if TL > 0 else R_base * r
        if env.ecbf_mode == "on":
            eF, a1, a2, a3, tm = env._ecbf_cache[w][mi]
            state_terms = eF ** 2 * MA + R_eff * eF * MA - R_eff ** 2 * MF
            a1_term = a1 * (-eF * MA + R_eff * MF)
            psi1_val = (-eF * MA + R_eff * MF) + a1 * (tm - MF)
            ub_ecbf = (state_terms + a1_term + a2 * psi1_val) / eF
            ub_cbf = R_eff * MF + a3 * (1.0 - MA - MF)
            C = max(0.0, min(C_nominal, ub_ecbf, ub_cbf))
        else:
            C = max(0.0, C_nominal)
        c_nom.append(C_nominal)
        c_fil.append(C)
        r_eff_all.append(R_eff)
    return demands, c_nom, c_fil, r_eff_all


def next_state(env, w, c_fil, r_eff_all):
    """Next (MA, MF) of every muscle of worker w for a given drive. Same arithmetic as the environment."""
    out = []
    for mi, m in enumerate(env.muscle_names):
        F = env.muscle_params[m]["F"]
        s = env.states[w][m]
        MA, MF = s["MA"], s["MF"]
        MA_n = max(0.0, MA + (c_fil[mi] - F * MA) * env.dt)
        MF_n = max(0.0, MF + (F * MA - r_eff_all[mi] * MF) * env.dt)
        if 1.0 - MA_n - MF_n < 0.0:
            t = MA_n + MF_n
            if t > 0:
                MA_n /= t
                MF_n /= t
        out.append((MA_n, MF_n))
    return out


FIELDS = [
    "group", "name", "seed", "method", "trained_filter", "filter", "as_trained", "episode",
    "reward", "reward_rest_log_term", "reward_work_log_term", "reward_violation_penalty",
    "reward_delivered_rule",
    "worker_steps", "work_steps", "rest_steps", "intended_work_steps", "shield_overrides", "rule2_switches",
    "task_heavy_lift", "task_light_sort", "task_carry", "task_overhead_reach", "task_push_cart",
    "demanded", "delivered", "delivered_share", "nominal_drive", "filtered_drive", "drive_share",
    "nominal_load_paid",
    "working_muscle_steps", "clipped_muscle_steps", "work_steps_with_clip",
    "viol_worker_steps_work", "viol_worker_steps_rest", "viol_muscle_steps_work", "viol_muscle_steps_rest",
    "viol_onsets_work", "viol_onsets_rest", "team_steps_safe", "team_steps", "safety_rate",
    "peak_fatigue", "peak_shoulder", "peak_ankle", "peak_knee", "peak_elbow", "peak_trunk", "peak_grip",
]


def run_episode(env, agent, method, tap, disagreement, want_trace, rule2=False, twin=None):
    """One episode. twin: an environment built with the run's own design rules, or None. It is
    stepped with the actions that the policy chose and compared with the values computed here."""
    is_ippo = method == "ippo"
    is_hcmarl = hasattr(agent, "mappo")
    n, T, M = env.n_workers, env.max_steps, env.n_muscles
    obs, _ = env.reset()
    if twin is not None:
        twin.reset()
    rest_idx = env.task_names.index("rest")
    acc = {k: 0.0 for k in FIELDS[8:]}
    peak = {m: 0.0 for m in env.muscle_names}
    prev_viol = np.zeros((n, M), dtype=bool)
    if want_trace:
        tr = dict(intended=np.zeros((T, n), np.int8), executed=np.zeros((T, n), np.int8),
                  c_nominal=np.zeros((T, n, M), np.float32), c_filtered=np.zeros((T, n, M), np.float32),
                  MA=np.zeros((T, n, M), np.float32), MF=np.zeros((T, n, M), np.float32),
                  reward=np.zeros((T, n), np.float32))
    for step in range(T):
        global_state = env._get_global_obs()
        if is_hcmarl and getattr(agent, "allocator", None) is not None:
            if step == 0 or agent.should_reallocate():
                fat = {}
                for agent_id in env.agents:
                    idx = int(agent_id.split("_")[1])
                    fat[agent_id] = max((env.states[idx][m]["MF"] for m in env.muscle_names), default=0.0)
                env.set_task_assignments(agent.allocate_tasks(fat))
        result = agent.get_actions(obs) if is_ippo else agent.get_actions(obs, global_state)
        actions = dict(result[0])
        policy_choice = {a: int(actions[a]) for a in actions}   # after a shield, before rule 2
        intended = dict(policy_choice)
        if tap is not None:
            for i, a in enumerate(sorted(obs.keys())):
                intended[a] = int(tap.last[i])
        # state before the step: drives and predicted next state
        pre = {}
        for a in env.agents:
            w = int(a.split("_")[1])
            task = env.task_names[int(actions[a])]
            demands, c_nom, c_fil, r_eff = filtered_drive(env, w, task)
            if rule2 and task != "rest" and any(cn > 1e-9 and cf <= 0.0 for cn, cf in zip(c_nom, c_fil)):
                # design rule 2: a muscle drive was set to zero, so the worker rests this step
                actions[a] = rest_idx
                task = "rest"
                demands, c_nom, c_fil, r_eff = filtered_drive(env, w, task)
            pre[a] = (w, task, demands, c_nom, c_fil, next_state(env, w, c_fil, r_eff))
        next_obs, rewards, terms, _, infos = env.step(actions)
        if twin is not None:
            _, twin_rewards, _, _, twin_infos = twin.step(policy_choice)
        team_safe = True
        for a in env.agents:
            w, task, demands, c_nom, c_fil, pred = pre[a]
            st = env.states[w]
            theta = env.theta_max_per_worker[w]
            MA = [st[m]["MA"] for m in env.muscle_names]
            MF = [st[m]["MF"] for m in env.muscle_names]
            for mi in range(M):
                if abs(pred[mi][0] - MA[mi]) > 1e-9 or abs(pred[mi][1] - MF[mi]) > 1e-9:
                    raise RuntimeError(f"state check failed at step {step}, {a}, muscle {mi}")
            clipped = sum(1 for mi in range(M) if c_nom[mi] > 1e-9 and (c_nom[mi] - c_fil[mi]) > 1e-9)
            if clipped != infos[a]["ecbf_interventions"]:
                raise RuntimeError(f"clip count check failed at step {step}, {a}")
            viol = np.array([MF[mi] > theta[m] for mi, m in enumerate(env.muscle_names)])
            n_viol = int(viol.sum())
            onsets = int((viol & ~prev_viol[w]).sum())
            prev_viol[w] = viol
            U = env.task_mgr.task_intensity(task)
            D = disagreement_utility(max(MF), env.kappa, disagreement)
            log_term = math.log(max(U - D, NSWF_EPSILON))
            if abs((log_term - 5.0 * n_viol) - rewards[a]) > 1e-9:
                raise RuntimeError(f"reward check failed at step {step}, {a}")
            if int(n_viol > 0) != infos[a]["violations"]:
                raise RuntimeError(f"violation check failed at step {step}, {a}")
            is_work = task != "rest"
            deliv = sum(min(MA[mi], float(demands[mi])) for mi in range(M)) if is_work else 0.0
            acc["reward"] += rewards[a]
            acc["reward_violation_penalty"] += 5.0 * n_viol
            reward_rule1 = math.log(max(deliv - D, NSWF_EPSILON)) - 5.0 * n_viol
            acc["reward_delivered_rule"] += reward_rule1
            if twin is not None:
                tst = twin.states[w]
                for m in env.muscle_names:
                    if abs(tst[m]["MA"] - st[m]["MA"]) > 1e-9 or abs(tst[m]["MF"] - st[m]["MF"]) > 1e-9:
                        raise RuntimeError(f"design-rule environment: state differs at step {step}, {a}, {m}")
                if twin_infos[a]["task"] != task:
                    raise RuntimeError(f"design-rule environment: executed task differs at step {step}, {a}")
                if twin_infos[a]["blocked_rest"] != int(policy_choice[a] != int(actions[a])):
                    raise RuntimeError(f"design-rule environment: rule 2 switch differs at step {step}, {a}")
                want = reward_rule1 if twin.reward_load == "delivered" else rewards[a]
                if abs(twin_rewards[a] - want) > 1e-9:
                    raise RuntimeError(f"design-rule environment: reward differs at step {step}, {a}")
            acc["worker_steps"] += 1
            acc["intended_work_steps"] += int(intended[a] != rest_idx)
            acc["shield_overrides"] += int(intended[a] != policy_choice[a])
            acc["rule2_switches"] += int(policy_choice[a] != int(actions[a]))
            if is_work:
                acc["work_steps"] += 1
                acc["reward_work_log_term"] += log_term
                acc["task_" + task] += 1
                acc["demanded"] += float(demands.sum())
                acc["delivered"] += deliv
                acc["nominal_drive"] += sum(c_nom)
                acc["filtered_drive"] += sum(c_fil)
                acc["nominal_load_paid"] += U
                acc["working_muscle_steps"] += int((demands > 0).sum())
                acc["clipped_muscle_steps"] += clipped
                acc["work_steps_with_clip"] += int(clipped > 0)
                acc["viol_worker_steps_work"] += int(n_viol > 0)
                acc["viol_muscle_steps_work"] += n_viol
                acc["viol_onsets_work"] += onsets
            else:
                acc["rest_steps"] += 1
                acc["reward_rest_log_term"] += log_term
                acc["viol_worker_steps_rest"] += int(n_viol > 0)
                acc["viol_muscle_steps_rest"] += n_viol
                acc["viol_onsets_rest"] += onsets
            if n_viol > 0:
                team_safe = False
            for mi, m in enumerate(env.muscle_names):
                peak[m] = max(peak[m], MF[mi])
            if want_trace:
                tr["intended"][step, w] = intended[a]
                tr["executed"][step, w] = int(actions[a])
                tr["c_nominal"][step, w] = c_nom
                tr["c_filtered"][step, w] = c_fil
                tr["MA"][step, w] = MA
                tr["MF"][step, w] = MF
                tr["reward"][step, w] = rewards[a]
        acc["team_steps"] += 1
        acc["team_steps_safe"] += int(team_safe)
        obs = next_obs
        if all(terms.values()):
            break
    total_check = acc["reward_rest_log_term"] + acc["reward_work_log_term"] - acc["reward_violation_penalty"]
    if abs(total_check - acc["reward"]) > 1e-6:
        raise RuntimeError("reward split does not add up")
    acc["delivered_share"] = acc["delivered"] / acc["demanded"] if acc["demanded"] > 0 else float("nan")
    acc["drive_share"] = acc["filtered_drive"] / acc["nominal_drive"] if acc["nominal_drive"] > 0 else float("nan")
    acc["safety_rate"] = acc["team_steps_safe"] / acc["team_steps"]
    acc["peak_fatigue"] = max(peak.values())
    for m in env.muscle_names:
        acc["peak_" + m] = peak[m]
    return acc, (tr if want_trace else None)


def main():
    rows = list(csv.DictReader(open(MANIFEST), delimiter="\t"))
    rows = [r for i, r in enumerate(rows) if i % N_SHARDS == SHARD]
    os.makedirs(os.path.join(OUT, "traces"), exist_ok=True)
    out_path = os.path.join(OUT, f"episodes_{SHARD}.csv")
    done = set()
    if os.path.exists(out_path):
        for r in csv.DictReader(open(out_path)):
            done.add((r["group"], r["name"], r["seed"], r["filter"], r["episode"]))
    f = open(out_path, "a", newline="")
    wr = csv.DictWriter(f, fieldnames=FIELDS)
    if not done:
        wr.writeheader()
    t0 = time.time()
    for ri, r in enumerate(rows):
        cfg = yaml.safe_load(open(r["config"]))
        is_rule = r["method"].startswith(("rule:", "const:"))
        run_state = None if is_rule else safe_load(r["run_state"])
        if run_state is not None and int(run_state.get("seed", r["seed"])) != int(r["seed"]):
            raise RuntimeError(f"seed in run_state differs from the manifest: {r}")
        n_ep = 1 if is_rule else N_EPISODES   # a fixed rule gives the same episode every time
        for condition in ("on", "off", "on_rule2"):
            filter_mode = "off" if condition == "off" else "on"
            if (r["group"], r["name"], r["seed"], condition, str(n_ep - 1)) in done:
                continue
            env, agent, trained_filter, disagreement = build(r["method"], cfg, run_state, filter_mode)
            twin = None
            if is_rule:
                trained_filter = "-"
                trained_condition = "-"
            else:
                load_weights(agent, r["method"], r["checkpoint"])
                reward_load, blocked_rest = design_rules_of(cfg)
                # the condition of the training: rule 2 acts only with the filter on
                trained_condition = "on_rule2" if (trained_filter == "on" and blocked_rest) else trained_filter
                if (reward_load != "nominal" or blocked_rest) and condition == trained_condition:
                    twin = build(r["method"], cfg, run_state, filter_mode, with_rules=True)[0]
            tap = SampleTap(agent.actor) if r["method"] == "shielded_mappo" else None
            # one fixed random stream per run, the same for both filter conditions
            torch.manual_seed(BASE_SEED + int(r["seed"]))
            np.random.seed(BASE_SEED + int(r["seed"]))
            for ep in range(n_ep):
                acc, tr = run_episode(env, agent, r["method"], tap, disagreement, want_trace=(ep == 0),
                                      rule2=(condition == "on_rule2"), twin=twin)
                if (r["group"], r["name"], r["seed"], condition, str(ep)) in done:
                    continue
                row = dict(group=r["group"], name=r["name"], seed=r["seed"], method=r["method"],
                           trained_filter=trained_filter, filter=condition,
                           as_trained=int(condition == trained_condition), episode=ep)
                row.update(acc)
                wr.writerow(row)
                if tr is not None:
                    np.savez_compressed(
                        os.path.join(OUT, "traces", f"{r['group']}__{r['name']}__seed{r['seed']}__filter_{condition}.npz"),
                        task_names=np.array(env.task_names), muscle_names=np.array(env.muscle_names),
                        theta=np.array([[env.theta_max_per_worker[w][m] for m in env.muscle_names]
                                        for w in range(env.n_workers)], np.float32), **tr)
            f.flush()
        print(f"[shard {SHARD}] {ri + 1}/{len(rows)} {r['group']}/{r['name']}/seed_{r['seed']} "
              f"done, {time.time() - t0:.0f} s", flush=True)
    f.close()


if __name__ == "__main__":
    main()

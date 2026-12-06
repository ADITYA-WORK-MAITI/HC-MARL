"""Switching and state-correction diagnostics for the fixed rules (Section VII-D).

1. Rule A (heavy lift, rest when some MF > ceiling - 0.01), filter on: where do the
   negative ECBF bounds and the negative psi1 values occur (first work step after rest,
   later work steps, rest steps)?
2. State corrections (clamps at zero, rescaling when MR < 0) for all 100 threshold rules
   of Appendix C (50 per filter setting), constant heavy lifting, and full rest.

The environment is built as in audit_rules.py. The per-muscle arithmetic repeats
WarehousePettingZoo._integrate, and each repeated next state is checked against the
environment's next state.

Usage: python -I extra_diag.py <repository root> <output directory>
"""
import json
import os
import sys

import numpy as np
import yaml

ROOT = os.path.abspath(sys.argv[1])
OUT = os.path.abspath(sys.argv[2])
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)
from hcmarl.envs.pettingzoo_wrapper import WarehousePettingZoo  # noqa: E402

cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "hcmarl_full_config.yaml")))
ENV, EC = cfg["environment"], cfg["ecbf"]
THETA = dict(ENV["theta_max"])
OVERRIDE = {m: {k: v for k, v in p.items() if k in ("F", "R", "r")} for m, p in ENV["muscle_groups"].items()}
LOG = open(os.path.join(OUT, "extra_report.txt"), "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


def make_env(mode):
    return WarehousePettingZoo(n_workers=1, max_steps=ENV["max_steps"], theta_max=THETA,
                               ecbf_mode=mode, action_mode="discrete", disagreement_type="divergent",
                               kappa=ENV["kappa"], dt=ENV["dt"], muscle_params_override=OVERRIDE,
                               ecbf_alpha1=EC["alpha1"], ecbf_alpha2=EC["alpha2"], ecbf_alpha3=EC["alpha3"])


def pre_step(env, mi, m, TL):
    """Same arithmetic, in the same order, as WarehousePettingZoo._integrate."""
    p = env.muscle_params[m]
    F, R_base, r = p["F"], p["R"], p["r"]
    s = env.states[0][m]
    MR, MA, MF = s["MR"], s["MA"], s["MF"]
    C_nominal = 1.0 * max(TL - MA, 0.0) if TL > 0 else 0.0
    R_eff = R_base if TL > 0 else R_base * r
    eF, a1, a2, a3, tm = env._ecbf_cache[0][mi]
    state_terms = eF**2 * MA + R_eff * eF * MA - R_eff**2 * MF
    a1_term = a1 * (-eF * MA + R_eff * MF)
    psi1_val = (-eF * MA + R_eff * MF) + a1 * (tm - MF)
    ub_ecbf = (state_terms + a1_term + a2 * psi1_val) / eF
    ub_cbf = R_eff * MF + a3 * (1.0 - MA - MF)
    C = max(0.0, min(C_nominal, ub_ecbf, ub_cbf)) if env.ecbf_mode == "on" else max(0.0, C_nominal)
    MA_raw = MA + (C - F * MA) * env.dt
    MF_raw = MF + (F * MA - R_eff * MF) * env.dt
    MA_n, MF_n = max(0.0, MA_raw), max(0.0, MF_raw)
    MR_n = 1.0 - MA_n - MF_n
    rescaled = MR_n < 0.0
    if rescaled:
        ssum = MA_n + MF_n
        if ssum > 0:
            MA_n /= ssum
            MF_n /= ssum
        MR_n = 0.0
    return dict(psi1=psi1_val, ub_ecbf=ub_ecbf, MF=MF, clamp=(MA_raw < 0.0) + (MF_raw < 0.0),
                rescaled=rescaled, next=(MR_n, MA_n, MF_n))


def episode(mode, policy):
    env = make_env(mode)
    env.reset()
    names = env.muscle_names
    tasks, rows = [], {m: [] for m in names}
    while True:
        a = policy(env)
        task = env.task_names[a]
        dem = env.task_mgr.get_demand_vector(task)
        cur = {m: pre_step(env, mi, m, dem[mi]) for mi, m in enumerate(names)}
        _, _, term, _, _ = env.step({"worker_0": a})
        for m in names:
            s = env.states[0][m]
            if any(float(x) != float(y) for x, y in zip((s["MR"], s["MA"], s["MF"]), cur[m]["next"])):
                raise RuntimeError(f"replica differs from the environment: {m}")
            rows[m].append(cur[m])
        tasks.append(task)
        if all(term.values()):
            break
    return names, tasks, rows


env0 = make_env("on")
TASK = {t: i for i, t in enumerate(env0.task_names)}
TASKS = [t for t in env0.task_names if t != "rest"]
MARGINS = [-0.05, -0.02, 0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]


def threshold_rule(task, margin):
    def act(env):
        st = env.states[0]
        if any(st[m]["MF"] > THETA[m] - margin for m in env.muscle_names):
            return TASK["rest"]
        return TASK[task]
    return act


say("Switching and state-correction diagnostics.")
say(f"numpy {np.__version__}")

# ------------------------------------------------------------------ 1. Rule A, where the problems occur
names, tasks, rows = episode("on", threshold_rule("heavy_lift", 0.01))
n = len(tasks)
kind = []
for k in range(n):
    if tasks[k] == "rest":
        kind.append("rest")
    elif k > 0 and tasks[k - 1] == "rest":
        kind.append("first work step after rest")
    else:
        kind.append("later work step")
say("\n=== 1. Rule A (heavy lift, margin 0.01), filter on, dt = 1 s: where the negative values occur ===")
say(f"steps: rest {kind.count('rest')}, first work step after rest {kind.count('first work step after rest')}, "
    f"later work steps {kind.count('later work step')}")
res1 = {}
for m in names:
    neg_b = {c: 0 for c in ("rest", "first work step after rest", "later work step")}
    neg_p = dict(neg_b)
    for k, r in enumerate(rows[m]):
        if r["ub_ecbf"] < 0:
            neg_b[kind[k]] += 1
        if r["psi1"] < 0:
            neg_p[kind[k]] += 1
    res1[m] = dict(neg_bound=neg_b, neg_psi1=neg_p)
    say(f"{m:9s} b_ECBF<0: {neg_b}")
    say(f"{'':9s} psi1<0:   {neg_p}")

# ------------------------------------------------------------------ 2. state corrections in all fixed rules
say("\n=== 2. State corrections in the fixed rules (one worker, 480 steps each) ===")
res2 = {}
for mode in ("on", "off"):
    per_rule = []
    for task in TASKS:
        for margin in MARGINS:
            _, tk, rw = episode(mode, threshold_rule(task, margin))
            resc = sum(sum(r["rescaled"] for r in rw[m]) for m in rw)
            clamps = sum(sum(r["clamp"] for r in rw[m]) for m in rw)
            steps_with_resc = sum(1 for k in range(len(tk)) if any(rw[m][k]["rescaled"] for m in rw))
            per_rule.append(dict(task=task, margin=margin, muscle_steps_rescaled=resc, steps_with_rescale=steps_with_resc,
                                 clamps=clamps))
    for label, pol in (("constant heavy lifting", lambda env: TASK["heavy_lift"]), ("rest for the whole episode", lambda env: TASK["rest"])):
        _, tk, rw = episode(mode, pol)
        per_rule.append(dict(task=label, margin=None,
                             muscle_steps_rescaled=sum(sum(r["rescaled"] for r in rw[m]) for m in rw),
                             steps_with_rescale=sum(1 for k in range(len(tk)) if any(rw[m][k]["rescaled"] for m in rw)),
                             clamps=sum(sum(r["clamp"] for r in rw[m]) for m in rw)))
    res2[mode] = per_rule
    grid = per_rule[:50]
    hit = [g for g in grid if g["muscle_steps_rescaled"] > 0]
    say(f"filter {mode}: threshold rules with any rescaling: {len(hit)} of 50; "
        f"rules with any clamp: {sum(1 for g in grid if g['clamps'] > 0)} of 50")
    if hit:
        worst = max(hit, key=lambda g: g["muscle_steps_rescaled"])
        say(f"   most rescaling: {worst['task']}, margin {worst['margin']:+.2f}: {worst['muscle_steps_rescaled']} muscle-steps, "
            f"{worst['steps_with_rescale']} of 480 steps")
    for g in per_rule:
        if g["margin"] is None or (g["task"] == "heavy_lift" and g["margin"] == 0.01) or \
                (g["task"] == "light_sort" and g["margin"] == 0.02):
            mg = "" if g["margin"] is None else f", margin {g['margin']:+.2f}"
            say(f"   {g['task']}{mg}: rescaled muscle-steps {g['muscle_steps_rescaled']}, "
                f"steps with a rescale {g['steps_with_rescale']} of 480, clamps {g['clamps']}")

json.dump(dict(numpy=np.__version__, rule_a_locations=res1, state_corrections=res2),
          open(os.path.join(OUT, "extra_summary.json"), "w"), indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
LOG.close()

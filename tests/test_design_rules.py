"""Tests of the two design-rule options of the environment (resubmission,
reviewer 1, point 1).

reward_load="delivered" is design rule 1 of the paper (pay for delivered
activation). blocked_rest=True is design rule 2 (a worker whose drive the
safety filter sets to zero on some muscle rests for the step). The defaults
keep the released behaviour.
"""
import math
import pathlib

import pytest
import yaml

from hcmarl.envs.pettingzoo_wrapper import WarehousePettingZoo
from hcmarl.envs.reward_functions import disagreement_utility, nswf_reward
from hcmarl.nswf_allocator import NSWF_EPSILON

ROOT = pathlib.Path(__file__).resolve().parents[1]
THETA = {"shoulder": 0.70, "ankle": 0.80, "knee": 0.60, "elbow": 0.45, "trunk": 0.65, "grip": 0.45}
RELEASED_INFO_KEYS = {"task", "fatigue", "violations", "cost", "ecbf_interventions",
                      "ecbf_clip_total", "barrier_violations"}


def make_env(n_workers=1, ecbf_mode="on", **kw):
    env = WarehousePettingZoo(n_workers=n_workers, theta_max=dict(THETA), ecbf_mode=ecbf_mode, **kw)
    env.reset()
    return env


def act(env, task):
    return {a: env.task_names.index(task) for a in env.agents}


def blocked_by_hand(env, w, task):
    """Design rule 2, written again from the bounds b_ECBF and b_CBF (Eqs. 7 and 8 of the paper)."""
    if env.ecbf_mode != "on" or task == "rest":
        return False
    demands = env.task_mgr.get_demand_vector(task)
    for mi, m in enumerate(env.muscle_names):
        TL = float(demands[mi])
        if TL <= 0:
            continue
        F, R = env.muscle_params[m]["F"], env.muscle_params[m]["R"]
        a1, a2, a3 = 0.05, 0.05, 0.1
        theta = env.theta_max_per_worker[w][m]
        MA, MF = env.states[w][m]["MA"], env.states[w][m]["MF"]
        c_nom = max(TL - MA, 0.0)
        if c_nom <= 1e-9:
            continue
        h_dot = -F * MA + R * MF
        psi1 = h_dot + a1 * (theta - MF)
        ub_ecbf = (F * F * MA + R * F * MA - R * R * MF + a1 * h_dot + a2 * psi1) / F
        ub_cbf = R * MF + a3 * (1.0 - MA - MF)
        if max(0.0, min(c_nom, ub_ecbf, ub_cbf)) <= 0.0:
            return True
    return False


def test_defaults_keep_the_released_reward_and_info():
    env = make_env(n_workers=2)
    assert env.reward_load == "nominal" and env.blocked_rest is False
    for step in range(120):
        task = "heavy_lift" if step % 3 else "carry"
        _, rewards, _, _, infos = env.step(act(env, task))
        for a in env.agents:
            w = int(a.split("_")[1])
            fatigue = {m: env.states[w][m]["MF"] for m in env.muscle_names}
            want = nswf_reward(env.task_mgr.task_intensity(task), fatigue, env.theta_max_per_worker[w])
            assert rewards[a] == want
            assert set(infos[a].keys()) == RELEASED_INFO_KEYS
            assert infos[a]["task"] == task


@pytest.mark.parametrize("ecbf_mode", ["on", "off"])
def test_rule1_pays_the_delivered_activation(ecbf_mode):
    env = make_env(ecbf_mode=ecbf_mode, reward_load="delivered")
    ref = make_env(ecbf_mode=ecbf_mode)
    for step in range(200):
        task = "heavy_lift" if step < 150 else "rest"
        _, rewards, _, _, infos = env.step(act(env, task))
        _, ref_rewards, _, _, _ = ref.step(act(ref, task))
        st = env.states[0]
        assert st == ref.states[0]                       # rule 1 changes the reward only
        demands = env.task_mgr.get_demand_vector(task)
        delivered = sum(min(st[m]["MA"], float(demands[mi])) for mi, m in enumerate(env.muscle_names)) if task != "rest" else 0.0
        mf = [st[m]["MF"] for m in env.muscle_names]
        n_viol = sum(1 for mi, m in enumerate(env.muscle_names) if mf[mi] > THETA[m])
        want = math.log(max(delivered - disagreement_utility(max(mf)), NSWF_EPSILON)) - 5.0 * n_viol
        assert rewards["worker_0"] == pytest.approx(want, abs=1e-12)
        if task == "rest":
            assert delivered == 0.0
            assert rewards["worker_0"] == pytest.approx(math.log(NSWF_EPSILON) - 5.0 * n_viol, abs=1e-12)
            assert rewards["worker_0"] == pytest.approx(ref_rewards["worker_0"], abs=1e-12)  # rest is paid alike
        assert infos["worker_0"]["blocked_rest"] == 0 and infos["worker_0"]["intended_task"] == task


def test_rule2_sends_a_blocked_worker_to_rest():
    env = make_env(blocked_rest=True)
    n_blocked = 0
    for step in range(480):
        before = {m: dict(env.states[0][m]) for m in env.muscle_names}
        blocked = blocked_by_hand(env, 0, "heavy_lift")
        _, rewards, _, _, infos = env.step(act(env, "heavy_lift"))
        info = infos["worker_0"]
        assert info["intended_task"] == "heavy_lift"
        assert info["blocked_rest"] == int(blocked)
        assert info["task"] == ("rest" if blocked else "heavy_lift")
        if blocked:
            n_blocked += 1
            for m in env.muscle_names:
                F, R, r = (env.muscle_params[m][k] for k in ("F", "R", "r"))
                MA, MF = before[m]["MA"], before[m]["MF"]
                # rest step: zero drive and the rest recovery rate R*r
                # (the state holds single-precision numbers under numpy 2, hence 1e-6)
                assert env.states[0][m]["MA"] == pytest.approx(max(0.0, MA - F * MA), abs=1e-6)
                assert env.states[0][m]["MF"] == pytest.approx(max(0.0, MF + F * MA - R * r * MF), abs=1e-6)
            mf = [env.states[0][m]["MF"] for m in env.muscle_names]
            n_viol = sum(1 for mi, m in enumerate(env.muscle_names) if mf[mi] > THETA[m])
            assert rewards["worker_0"] == pytest.approx(math.log(NSWF_EPSILON) - 5.0 * n_viol, abs=1e-12)
            assert info["ecbf_interventions"] == 0
    assert 0 < n_blocked < 480


def test_rule2_equals_the_released_environment_with_rest_substituted_from_outside():
    """The replays of the paper apply rule 2 outside the environment. The
    option inside the environment must give the same episode."""
    inside = make_env(n_workers=2, blocked_rest=True)
    outside = make_env(n_workers=2)
    plan = ["heavy_lift"] * 200 + ["overhead_reach"] * 100 + ["carry"] * 100 + ["heavy_lift"] * 80
    for task in plan:
        actions = {}
        for a in outside.agents:
            w = int(a.split("_")[1])
            actions[a] = outside.task_names.index("rest" if blocked_by_hand(outside, w, task) else task)
        _, r_out, _, _, i_out = outside.step(actions)
        _, r_in, _, _, i_in = inside.step(act(inside, task))
        assert inside.states == outside.states
        for a in outside.agents:
            assert r_in[a] == r_out[a]
            assert i_in[a]["task"] == i_out[a]["task"]


def test_rule2_never_acts_with_the_filter_off_or_at_low_fatigue():
    off = make_env(ecbf_mode="off", blocked_rest=True)
    ref = make_env(ecbf_mode="off")
    for _ in range(480):
        _, r1, _, _, infos = off.step(act(off, "heavy_lift"))
        _, r2, _, _, _ = ref.step(act(ref, "heavy_lift"))
        assert infos["worker_0"]["blocked_rest"] == 0 and r1 == r2
    assert off.states == ref.states
    on = make_env(blocked_rest=True)
    _, _, _, _, infos = on.step(act(on, "light_sort"))
    assert infos["worker_0"]["blocked_rest"] == 0 and infos["worker_0"]["task"] == "light_sort"


def episode_total(n_workers=6, **kw):
    env = make_env(n_workers=n_workers, **kw)
    total, rest_steps, viol_steps = 0.0, 0, 0
    for _ in range(480):
        _, rewards, _, _, infos = env.step(act(env, "heavy_lift"))
        total += sum(rewards.values())
        rest_steps += sum(1 for a in infos if infos[a]["task"] == "rest")
        viol_steps += int(any(infos[a]["violations"] for a in infos))
    return total, rest_steps, viol_steps


def test_constant_heavy_lifting_reproduces_the_replay_values_of_the_paper():
    """Reference values from the replays of the paper (Section VII-C), which were made with
    the rules applied outside the environment by the replay script."""
    total, rest_steps, viol_steps = episode_total(blocked_rest=True)
    assert total == pytest.approx(-2716.1, abs=0.06)             # rule 2, filter on
    assert rest_steps / 2880 == pytest.approx(0.185, abs=0.0005)
    assert viol_steps == 0
    total, _, _ = episode_total(reward_load="delivered")
    assert total == pytest.approx(-64099.8, abs=0.06)            # rule 1, filter on
    total, _, _ = episode_total(ecbf_mode="off", reward_load="delivered")
    assert total == pytest.approx(-31810.8, abs=0.06)            # rule 1, filter off
    total, _, _ = episode_total(blocked_rest=True, reward_load="delivered")
    assert total == pytest.approx(-9227.4, abs=0.06)             # both rules, filter on
    total, _, _ = episode_total()
    assert total == pytest.approx(-58163.1, abs=0.06)            # released reward, filter on


def test_invalid_options_are_rejected():
    with pytest.raises(ValueError):
        make_env(reward_load="something_else")
    with pytest.raises(ValueError):
        WarehousePettingZoo(n_workers=1, action_mode="continuous", reward_load="delivered")
    with pytest.raises(ValueError):
        WarehousePettingZoo(n_workers=1, action_mode="continuous", blocked_rest=True)


def load(name):
    return yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name, base, rules", [
    ("rule1_filter_on_config.yaml", "ablation_no_mmicrl.yaml", {"reward_load": "delivered", "blocked_rest": False}),
    ("rule2_filter_on_config.yaml", "ablation_no_mmicrl.yaml", {"reward_load": "nominal", "blocked_rest": True}),
    ("rule1_mappo_config.yaml", "mappo_config.yaml", {"reward_load": "delivered", "blocked_rest": False}),
    ("rules12_filter_on_config.yaml", "ablation_no_mmicrl.yaml", {"reward_load": "delivered", "blocked_rest": True}),
])
def test_rule_configs_equal_their_base_plus_the_rules(name, base, rules):
    cfg = load(name)
    assert cfg.pop("design_rules") == rules
    if rules["blocked_rest"]:
        # under rule 2 the lazy-agent stop of train.py is switched off
        assert cfg.pop("lazy_agent_kill_switch") == {"threshold": 0.1, "window_steps": 1000000000}
    assert "lazy_agent_kill_switch" not in load(base)
    assert cfg == load(base)
    assert "design_rules" not in load(base)


@pytest.mark.parametrize("name, total_steps", [
    ("single_worker_mappo_config.yaml", 2000000),
    ("single_worker_mappo_long_config.yaml", 12000960),
])
def test_single_worker_configs_equal_mappo_except_workers_and_length(name, total_steps):
    cfg, base = load(name), load("mappo_config.yaml")
    assert cfg["environment"].pop("n_workers") == 1 and base["environment"].pop("n_workers") == 6
    assert cfg["training"].pop("total_steps") == total_steps and base["training"].pop("total_steps") == 2000000
    assert cfg == base

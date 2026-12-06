"""Tests of the two baseline corrections made for the resubmission
(reviewer 1, point 4): the Shielded-MAPPO likelihood and the MAPPO-Lag
PID update."""
import numpy as np
import pytest
import torch

from hcmarl.agents.mappo_lag import MAPPOLagrangian
from hcmarl.agents.shielded_mappo import ShieldedMAPPO

MUSCLES = ["shoulder", "ankle", "knee", "elbow", "trunk", "grip"]
THETA = {"shoulder": 0.70, "ankle": 0.80, "knee": 0.60, "elbow": 0.45, "trunk": 0.65, "grip": 0.45}
TASKS = ["heavy_lift", "light_sort", "rest"]
DEMANDS = {"heavy_lift": {m: 0.4 for m in MUSCLES}, "light_sort": {m: 0.1 for m in MUSCLES},
           "rest": {m: 0.0 for m in MUSCLES}}
OBS_DIM = 3 * len(MUSCLES) + 1


def make_shield(likelihood):
    torch.manual_seed(0)
    return ShieldedMAPPO(obs_dim=OBS_DIM, global_obs_dim=2 * OBS_DIM, n_actions=3, n_agents=2,
                         muscle_names=MUSCLES, theta_max=THETA, task_names=TASKS, task_demands=DEMANDS,
                         likelihood=likelihood, device="cpu")


def obs_with_mf(mf):
    o = np.zeros(OBS_DIM, dtype=np.float32)
    for mi in range(len(MUSCLES)):
        o[mi * 3 + 2] = mf
    return o


def logp(agent, obs, action):
    with torch.no_grad():
        logits = agent.actor(torch.from_numpy(obs).float().unsqueeze(0))
        return float(torch.distributions.Categorical(logits=logits).log_prob(torch.tensor([action])))


@pytest.mark.parametrize("likelihood", ["intended", "executed_rest"])
def test_shield_always_executes_rest_when_fatigue_is_high(likelihood):
    agent = make_shield(likelihood)
    obs = {"worker_0": obs_with_mf(0.9), "worker_1": obs_with_mf(0.9)}
    for _ in range(50):
        actions, _, _ = agent.get_actions(obs, np.zeros(2 * OBS_DIM, dtype=np.float32))
        assert all(a == agent.rest_action_idx for a in actions.values())


def test_intended_mode_keeps_sampled_action_and_its_probability():
    agent = make_shield("intended")
    obs = {"worker_0": obs_with_mf(0.9), "worker_1": obs_with_mf(0.9)}
    seen_non_rest = False
    for _ in range(200):
        actions, log_probs, _ = agent.get_actions(obs, np.zeros(2 * OBS_DIM, dtype=np.float32))
        for a_id in obs:
            intended = int(agent.last_intended_actions[a_id])
            assert log_probs[a_id] == pytest.approx(logp(agent, obs[a_id], intended), abs=1e-5)
            assert actions[a_id] == agent.rest_action_idx
            seen_non_rest |= intended != agent.rest_action_idx
    assert seen_non_rest  # the buffer action differs from the executed action in some calls


def test_legacy_mode_stores_probability_of_rest():
    agent = make_shield("executed_rest")
    obs = {"worker_0": obs_with_mf(0.9), "worker_1": obs_with_mf(0.9)}
    actions, log_probs, _ = agent.get_actions(obs, np.zeros(2 * OBS_DIM, dtype=np.float32))
    assert agent.last_intended_actions is None
    for a_id in obs:
        assert log_probs[a_id] == pytest.approx(logp(agent, obs[a_id], agent.rest_action_idx), abs=1e-5)


def test_no_shielding_at_low_fatigue_in_either_mode():
    for mode in ("intended", "executed_rest"):
        agent = make_shield(mode)
        obs = {"worker_0": obs_with_mf(0.1), "worker_1": obs_with_mf(0.1)}
        actions, log_probs, _ = agent.get_actions(obs, np.zeros(2 * OBS_DIM, dtype=np.float32))
        for a_id in obs:
            assert log_probs[a_id] == pytest.approx(logp(agent, obs[a_id], int(actions[a_id])), abs=1e-5)


def make_lag(mode):
    return MAPPOLagrangian(obs_dim=OBS_DIM, global_obs_dim=2 * OBS_DIM, n_actions=3, n_agents=2,
                           cost_limit=0.1, device="cpu", pid_mode=mode)


def test_reference_pid_follows_stooke_algorithm_2():
    agent = make_lag("reference")
    kp, ki, kd, d = agent._pid_kp, agent._pid_ki, agent._pid_kd, agent.cost_limit
    costs = [0.50, 0.30, 0.02, 0.01, 0.00, 0.40, 0.05]
    integral, prev = 0.0, 0.0
    for jc in costs:
        delta = jc - d
        deriv = max(0.0, jc - prev)
        integral = max(0.0, integral + delta)
        want = max(0.0, kp * delta + ki * integral + kd * deriv)
        prev = jc
        agent.update_lambda(jc)
        assert agent._pid_integral >= 0.0
        assert agent.lam == pytest.approx(max(want, 1e-8), rel=1e-6, abs=1e-9)


def test_reference_integral_does_not_wind_down_below_zero():
    agent = make_lag("reference")
    for _ in range(1000):
        agent.update_lambda(0.0)       # far below the limit for a long time
    assert agent._pid_integral == 0.0
    agent.update_lambda(0.5)           # one episode above the limit
    assert agent.lam > 0.3             # the multiplier reacts at once


def test_legacy_integral_winds_down_and_delays_the_reaction():
    agent = make_lag("legacy")
    for _ in range(1000):
        agent.update_lambda(0.0)
    assert agent._pid_integral < 0.0
    agent.update_lambda(0.5)
    assert agent.lam < 1e-6            # the negative integral holds the multiplier at zero


def test_pid_state_survives_save_and_load(tmp_path):
    a = make_lag("reference")
    for jc in (0.5, 0.4, 0.3):
        a.update_lambda(jc)
    a.save(str(tmp_path / "ck.pt"))
    b = make_lag("reference")
    b.load(str(tmp_path / "ck.pt"))
    a.update_lambda(0.2)
    b.update_lambda(0.2)
    assert b.lam == pytest.approx(a.lam, rel=1e-9)
    assert b._pid_integral == pytest.approx(a._pid_integral)


def test_logger_extra_column_is_appended_and_default_header_is_unchanged(tmp_path):
    import csv
    from hcmarl.logger import HCMARLLogger
    plain = HCMARLLogger(log_dir=str(tmp_path / "plain"))
    plain.log_episode({"cumulative_reward": -1.0, "controller_cost": 0.2})
    extra = HCMARLLogger(log_dir=str(tmp_path / "extra"), extra_columns=["controller_cost"])
    extra.log_episode({"cumulative_reward": -1.0, "controller_cost": 0.2})
    h_plain = next(csv.reader(open(tmp_path / "plain" / "training_log.csv")))
    rows = list(csv.DictReader(open(tmp_path / "extra" / "training_log.csv")))
    assert h_plain == HCMARLLogger.CSV_COLUMNS          # released header, 28 columns
    assert list(rows[0].keys()) == HCMARLLogger.CSV_COLUMNS + ["controller_cost"]
    assert float(rows[0]["controller_cost"]) == pytest.approx(0.2)

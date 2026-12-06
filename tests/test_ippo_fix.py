"""Tests of the IPPO correction made for the resubmission (reviewer 1,
point 2): the critic learning rate and the per-worker critic values in
the rollout buffer. The "released" mode keeps the earlier behaviour."""
import importlib.util
import pathlib

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
OBS_DIM, N_ACTIONS, N_AGENTS = 19, 6, 6
AGENTS = [f"worker_{i}" for i in range(N_AGENTS)]


def load_train_module():
    spec = importlib.util.spec_from_file_location("hcmarl_train_script", ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_agent(mode=None, batch_size=12):
    algo = {"lr_actor": 3e-4, "lr_critic": 1e-3, "batch_size": batch_size, "n_epochs": 2}
    if mode is not None:
        algo["ippo_mode"] = mode
    torch.manual_seed(0)
    return load_train_module().create_agent("ippo", OBS_DIM, N_AGENTS * OBS_DIM, N_ACTIONS, N_AGENTS,
                                            {"algorithm": algo}, "cpu")


def random_obs(rng):
    return {a: rng.standard_normal(OBS_DIM).astype(np.float32) for a in AGENTS}


def store_steps(agent, n_steps, seed=1):
    """Fill the buffer through the method that scripts/train.py calls."""
    rng = np.random.default_rng(seed)
    history = []
    for t in range(n_steps):
        obs = random_obs(rng)
        actions, log_probs, values = agent.get_actions(obs)
        rewards = {a: float(rng.standard_normal()) for a in AGENTS}
        terms = {a: t == n_steps - 1 for a in AGENTS}
        agent.store_timestep(obs, actions, log_probs, rewards, terms, values)
        history.append((obs, values, rewards))
    return history


def lr_of(optimizer):
    return optimizer.param_groups[0]["lr"]


def test_corrected_mode_is_the_default_and_uses_the_critic_learning_rate():
    for agent in (make_agent(), make_agent("corrected")):
        assert agent.value_store == "per_worker"
        assert lr_of(agent.actor_optim) == pytest.approx(3e-4)
        assert lr_of(agent.critic_optim) == pytest.approx(1e-3)


def test_released_mode_uses_the_actor_learning_rate_for_the_critic():
    agent = make_agent("released")
    assert agent.value_store == "first_worker"
    assert lr_of(agent.actor_optim) == pytest.approx(3e-4)
    assert lr_of(agent.critic_optim) == pytest.approx(3e-4)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        make_agent("something_else")


def test_corrected_mode_stores_the_value_of_every_worker():
    agent = make_agent("corrected")
    history = store_steps(agent, 4)
    assert agent.buffer._n_steps == 4
    for t, (_, values, _) in enumerate(history):
        stored = agent.buffer._values[t]
        for a in AGENTS:
            assert stored[a] == pytest.approx(values[a], abs=1e-7)
        assert len({round(stored[a], 6) for a in AGENTS}) > 1  # the workers have different values


def test_released_mode_stores_the_value_of_worker_0_for_all_workers():
    agent = make_agent("released")
    history = store_steps(agent, 4)
    for t, (obs, _, _) in enumerate(history):
        with torch.no_grad():
            v0 = float(agent.critic(torch.from_numpy(obs["worker_0"]).float()).item())
        stored = agent.buffer._values[t]
        for a in AGENTS:
            assert stored[a] == pytest.approx(v0, abs=1e-6)


def test_corrected_returns_follow_gae_with_per_worker_values():
    agent = make_agent("corrected")
    history = store_steps(agent, 5)
    gamma, lam = 0.99, 0.95
    last_values = {a: 0.1 * (i + 1) for i, a in enumerate(AGENTS)}
    adv, ret = agent.buffer.compute_returns(last_values, gamma, lam)
    adv = adv.reshape(5, N_AGENTS)
    ret = ret.reshape(5, N_AGENTS)
    for i, a in enumerate(AGENTS):
        values = [h[1][a] for h in history]
        rewards = [h[2][a] for h in history]
        gae = 0.0
        for t in reversed(range(5)):
            if t == 4:
                next_value, not_done = last_values[a], 1.0   # truncated episode: bootstrap kept
            else:
                next_value, not_done = values[t + 1], 1.0     # no termination before the last step
            delta = rewards[t] + gamma * next_value * not_done - values[t]
            gae = delta + gamma * lam * not_done * gae
            assert adv[t, i] == pytest.approx(gae, abs=1e-6)
            assert ret[t, i] == pytest.approx(gae + values[t], abs=1e-6)


@pytest.mark.parametrize("mode", ["corrected", "released"])
def test_update_runs_and_clears_the_buffer(mode):
    agent = make_agent(mode, batch_size=12)
    store_steps(agent, 4)
    out = agent.update()
    assert np.isfinite(out["actor_loss"]) and np.isfinite(out["critic_loss"])
    assert agent.buffer._n_steps == 0


def test_both_modes_sample_the_same_actions_from_the_same_seed():
    """The correction changes what is stored and how fast the critic learns.
    It does not change the networks or how actions are sampled."""
    a, b = make_agent("corrected"), make_agent("released")
    for pa, pb in zip(a.actor.parameters(), b.actor.parameters()):
        assert torch.equal(pa, pb)
    for pa, pb in zip(a.critic.parameters(), b.critic.parameters()):
        assert torch.equal(pa, pb)
    obs = random_obs(np.random.default_rng(3))
    torch.manual_seed(5)
    act_a, lp_a, val_a = a.get_actions(obs)
    torch.manual_seed(5)
    act_b, lp_b, val_b = b.get_actions(obs)
    assert act_a == act_b and lp_a == lp_b and val_a == val_b

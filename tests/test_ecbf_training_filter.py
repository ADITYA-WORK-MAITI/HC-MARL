"""Tests of the safety filter as the training environment applies it.

Added for the resubmission (reviewer 2, point 7). The training environment
(hcmarl/envs/pettingzoo_wrapper.py, method _integrate) applies its own inline
copy of the filter. These tests check that copy against
ECBFFilter.filter_analytical, check both barrier conditions where the filter is
feasible, check the zero-drive fallback where it is not, compare the analytical
filter with the QP filter, and pin the constant heavy-lifting replay of Table 12.
"""
from pathlib import Path

import numpy as np
import pytest
import yaml

from hcmarl.ecbf_filter import ECBFFilter, ECBFParams
from hcmarl.envs.pettingzoo_wrapper import WarehousePettingZoo
from hcmarl.three_cc_r import SHOULDER, ThreeCCrState

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(ROOT / "config" / "hcmarl_full_config.yaml"))
ENVC, EC = CFG["environment"], CFG["ecbf"]
THETA = dict(ENVC["theta_max"])
OVERRIDE = {m: {k: v for k, v in p.items() if k in ("F", "R", "r")}
            for m, p in ENVC["muscle_groups"].items()}
TOL = 1e-12

# The state grid of the EXP0 self-test, without the points where MA + MF > 1.
GRID = [(float(MA), float(MF))
        for MF in np.linspace(0.0, 0.85, 18)
        for MA in np.linspace(0.0, 0.6, 7)
        if MA + MF <= 1.0 + 1e-12]


def make_env(mode="on"):
    """The training environment with the HC-MARL configuration and one worker."""
    return WarehousePettingZoo(
        n_workers=1, max_steps=ENVC["max_steps"], theta_max=THETA, ecbf_mode=mode,
        action_mode="discrete", disagreement_type="divergent", kappa=ENVC["kappa"],
        dt=ENVC["dt"], muscle_params_override=OVERRIDE, ecbf_alpha1=EC["alpha1"],
        ecbf_alpha2=EC["alpha2"], ecbf_alpha3=EC["alpha3"])


def euler_next(MA, MF, C, F, R_eff, dt):
    """One Euler step with the clamps at zero and the rescaling of _integrate."""
    MA_n = max(0.0, MA + (C - F * MA) * dt)
    MF_n = max(0.0, MF + (F * MA - R_eff * MF) * dt)
    MR_n = 1.0 - MA_n - MF_n
    if MR_n < 0.0:
        s = MA_n + MF_n
        MA_n, MF_n, MR_n = MA_n / s, MF_n / s, 0.0
    return MR_n, MA_n, MF_n


def grid_cases():
    """Every task, muscle and grid state, with the filter quantities of filter_analytical."""
    env = make_env()
    env.reset()
    for task in env.task_names:
        dem = env.task_mgr.get_demand_vector(task)
        for MA, MF in GRID:
            MR = max(0.0, 1.0 - MA - MF)
            for mi, m in enumerate(env.muscle_names):
                filt = env.ecbf_filters[0][m]
                TL = dem[mi]
                C_nom = max(TL - MA, 0.0) if TL > 0 else 0.0
                R_eff = filt.muscle.R if TL > 0 else filt.muscle.Rr
                C, _ = filt.filter_analytical(ThreeCCrState(MR=MR, MA=MA, MF=MF), float(C_nom), float(TL))
                yield env, task, m, filt, MR, MA, MF, float(C_nom), R_eff, C


def test_environment_filter_matches_filter_analytical():
    """The inline filter of _integrate gives the same next state as filter_analytical."""
    env = make_env()
    env.reset()
    n = 0
    for task in env.task_names:
        dem = env.task_mgr.get_demand_vector(task)
        for MA, MF in GRID:
            MR = max(0.0, 1.0 - MA - MF)
            for m in env.muscle_names:
                env.states[0][m] = {"MR": MR, "MA": MA, "MF": MF}
            env._integrate(0, task)
            for mi, m in enumerate(env.muscle_names):
                filt = env.ecbf_filters[0][m]
                TL = dem[mi]
                C_nom = max(TL - MA, 0.0) if TL > 0 else 0.0
                C, _ = filt.filter_analytical(ThreeCCrState(MR=MR, MA=MA, MF=MF), float(C_nom), float(TL))
                p = env.muscle_params[m]
                R_eff = p["R"] if TL > 0 else p["R"] * p["r"]
                want = euler_next(MA, MF, C, p["F"], R_eff, env.dt)
                got = env.states[0][m]
                # 1e-6 allows for float32 rounding of the target load under NumPy 2;
                # a different drive would change the next state by far more.
                assert got["MR"] == pytest.approx(want[0], abs=1e-6)
                assert got["MA"] == pytest.approx(want[1], abs=1e-6)
                assert got["MF"] == pytest.approx(want[2], abs=1e-6)
                n += 1
    assert n == len(env.task_names) * len(GRID) * len(env.muscle_names)


def test_filter_is_the_projection_of_eqs_19_and_23():
    for env, task, m, filt, MR, MA, MF, C_nom, R_eff, C in grid_cases():
        b_ecbf = filt.ecbf_upper_bound(MA, MF, R_eff)
        b_cbf = filt.cbf_upper_bound(MA, MF, R_eff)
        assert C == max(0.0, min(C_nom, b_ecbf, b_cbf))
        assert 0.0 <= C <= C_nom


def test_barrier_conditions_hold_when_both_bounds_are_nonnegative():
    a1, a2, a3 = EC["alpha1"], EC["alpha2"], EC["alpha3"]
    n = 0
    for env, task, m, filt, MR, MA, MF, C_nom, R_eff, C in grid_cases():
        if filt.ecbf_upper_bound(MA, MF, R_eff) < 0.0 or filt.cbf_upper_bound(MA, MF, R_eff) < 0.0:
            continue
        ecbf = filt.h_ddot(MA, MF, C, R_eff) + a1 * filt.h_dot(MA, MF, R_eff) + a2 * filt.psi_1(MA, MF, R_eff)
        cbf = filt.h2_dot(MF, C, R_eff) + a3 * MR
        assert ecbf >= -TOL, (task, m, MA, MF)
        assert cbf >= -TOL, (task, m, MA, MF)
        n += 1
    assert n > 0


def test_negative_ecbf_bound_gives_zero_drive_and_violates_the_condition():
    """Fallback: with a negative bound, C = 0 and the ECBF condition fails (no guarantee)."""
    a1, a2 = EC["alpha1"], EC["alpha2"]
    n = 0
    for env, task, m, filt, MR, MA, MF, C_nom, R_eff, C in grid_cases():
        if filt.ecbf_upper_bound(MA, MF, R_eff) >= 0.0:
            continue
        assert C == 0.0
        ecbf = filt.h_ddot(MA, MF, C, R_eff) + a1 * filt.h_dot(MA, MF, R_eff) + a2 * filt.psi_1(MA, MF, R_eff)
        assert ecbf < 0.0
        n += 1
    assert n > 0  # the case occurs on the grid


def test_qp_filter_matches_analytical_filter_on_exp0_grid():
    filt = ECBFFilter(muscle=SHOULDER, ecbf_params=ECBFParams(theta_max=0.70, alpha1=0.05, alpha2=0.05, alpha3=0.1))
    TL = 0.55
    for MA, MF in GRID:
        state = ThreeCCrState(MR=max(0.0, 1.0 - MA - MF), MA=MA, MF=MF)
        C_nom = max(TL - MA, 0.0)
        C_an, _ = filt.filter_analytical(state, C_nominal=C_nom, target_load=TL)
        C_qp, _ = filt.filter(state, C_nominal=C_nom, target_load=TL)
        # OSQP stops at its default tolerance; on this grid its drive differs from
        # the exact projection by up to 1.4e-3 (an interior-point solver: < 1e-4).
        assert C_qp == pytest.approx(C_an, abs=2e-3), (MA, MF)


def test_constant_heavy_lifting_replay_matches_table_12():
    """One worker, heavy lifting at every step, filter on (Table 12 and reviewer 1, point 3)."""
    env = make_env()
    env.reset()
    a = env.task_names.index("heavy_lift")
    grip = env.ecbf_filters[0]["grip"]
    peak = {m: 0.0 for m in env.muscle_names}
    first_negative_bound = first_above = None
    free = 0
    for k in range(ENVC["max_steps"]):
        s = env.states[0]["grip"]
        if first_negative_bound is None and grip.ecbf_upper_bound(s["MA"], s["MF"], grip.muscle.R) < 0.0:
            first_negative_bound = k
        env.step({"worker_0": a})
        st = env.states[0]
        if first_above is None and st["grip"]["MF"] > THETA["grip"]:
            first_above = k + 1
        for m in env.muscle_names:
            peak[m] = max(peak[m], st[m]["MF"])
        free += all(st[m]["MF"] <= THETA[m] for m in env.muscle_names)
    assert first_negative_bound == 56   # seconds
    assert first_above == 101           # seconds
    table7 = {"shoulder": 0.720, "ankle": 0.245, "knee": 0.643, "elbow": 0.523, "trunk": 0.792, "grip": 0.667}
    for m, v in table7.items():
        assert round(peak[m], 3) == v, m
    assert round(free / ENVC["max_steps"], 3) == 0.208

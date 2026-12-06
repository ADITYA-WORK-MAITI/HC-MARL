"""Filter diagnostics under constant heavy lifting (Section VII-D).

The script runs the released environment (hcmarl/envs/pettingzoo_wrapper.py)
with the HC-MARL configuration file, built the same way as in the released
supplementary script audit_rules.py: one worker, discrete mode, filter on.

Before every step it recomputes, from the state before the step, the
quantities that WarehousePettingZoo._integrate uses for each muscle:
  h = theta - MF, psi1 = hdot + alpha1*h, b_ECBF (Eq. 19), b_CBF (Eq. 23),
  C_nom = kp*(TL - MA)^+ and C = max(0, min(C_nom, b_ECBF, b_CBF)).
It then repeats the Euler update of _integrate, including the clamps at zero
and the rescaling when MR < 0, and checks that the repeated next state equals
the next state of the environment exactly. The run stops if they differ.

Time convention: the state before step k is the state at time t = k*dt.
The bound computed at step k therefore belongs to time t = k*dt. The state
after step k belongs to time t = (k+1)*dt. With dt = 1, one step is one second.

Usage: python -I replay_heavy.py <repository root> <output directory>
"""
import csv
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
from hcmarl.three_cc_r import get_muscle  # noqa: E402

cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "hcmarl_full_config.yaml")))
ENV, EC = cfg["environment"], cfg["ecbf"]
THETA = dict(ENV["theta_max"])
OVERRIDE = {m: {k: v for k, v in p.items() if k in ("F", "R", "r")} for m, p in ENV["muscle_groups"].items()}
HORIZON = float(ENV["max_steps"]) * float(ENV["dt"])  # 480 steps of one second

LOG = open(os.path.join(OUT, "report.txt"), "w")


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


def make_env(mode, dt, max_steps):
    return WarehousePettingZoo(n_workers=1, max_steps=max_steps, theta_max=THETA,
                               ecbf_mode=mode, action_mode="discrete", disagreement_type="divergent",
                               kappa=ENV["kappa"], dt=dt, muscle_params_override=OVERRIDE,
                               ecbf_alpha1=EC["alpha1"], ecbf_alpha2=EC["alpha2"], ecbf_alpha3=EC["alpha3"])


FIELDS = ("MR", "MA", "MF", "psi1", "ub_ecbf", "ub_cbf", "C_nom", "C")
SET_BY = ("nominal", "ecbf", "cbf", "fallback", "none")  # what set the drive at a step


def pre_step(env, mi, m, TL):
    """Same arithmetic, in the same order, as WarehousePettingZoo._integrate."""
    p = env.muscle_params[m]
    F, R_base, r = p["F"], p["R"], p["r"]
    s = env.states[0][m]
    MR, MA, MF = s["MR"], s["MA"], s["MF"]
    kp = 1.0
    C_nominal = kp * max(TL - MA, 0.0) if TL > 0 else 0.0
    R_eff = R_base if TL > 0 else R_base * r
    eF, a1, a2, a3, tm = env._ecbf_cache[0][mi]
    state_terms = eF**2 * MA + R_eff * eF * MA - R_eff**2 * MF
    a1_term = a1 * (-eF * MA + R_eff * MF)
    psi1_val = (-eF * MA + R_eff * MF) + a1 * (tm - MF)
    ub_ecbf = (state_terms + a1_term + a2 * psi1_val) / eF
    ub_cbf = R_eff * MF + a3 * (1.0 - MA - MF)
    if env.ecbf_mode == "on":
        C = min(C_nominal, ub_ecbf, ub_cbf)
        C = max(0.0, C)
    else:
        C = max(0.0, C_nominal)
    dMA = C - F * MA
    dMF = F * MA - R_eff * MF
    MA_raw = MA + dMA * env.dt
    MF_raw = MF + dMF * env.dt
    MA_n = max(0.0, MA_raw)
    MF_n = max(0.0, MF_raw)
    MR_n = 1.0 - MA_n - MF_n
    rescaled = MR_n < 0.0
    if rescaled:
        ssum = MA_n + MF_n
        if ssum > 0:
            MA_n /= ssum
            MF_n /= ssum
        MR_n = 0.0
    if env.ecbf_mode != "on":
        set_by = 4
    elif C == 0.0 and min(C_nominal, ub_ecbf, ub_cbf) < 0.0:
        set_by = 3  # a bound is negative, so the drive is set to zero
    elif C == C_nominal:
        set_by = 0
    elif C == ub_ecbf:
        set_by = 1
    else:
        set_by = 2
    vals = (MR, MA, MF, psi1_val, ub_ecbf, ub_cbf, C_nominal, C)
    return vals, set_by, MA_raw < 0.0, MF_raw < 0.0, rescaled, (MR_n, MA_n, MF_n), R_eff, tm


def run(policy, mode="on", dt=1.0, horizon=HORIZON):
    """Run one episode. Arrays hold the state before each step; 'final' is the state after the last step."""
    n = int(round(horizon / dt))
    env = make_env(mode, dt, n)
    env.reset()
    names = env.muscle_names
    for m in names:  # the filter takes F from the registry; the dynamics take F from the configuration file
        assert env.muscle_params[m]["F"] == get_muscle(m).F, m
    A = {m: {k: np.empty(n) for k in FIELDS} for m in names}
    for m in names:
        A[m]["set_by"] = np.empty(n, dtype=np.int8)
        A[m]["clamp_MA"] = np.zeros(n, dtype=bool)
        A[m]["clamp_MF"] = np.zeros(n, dtype=bool)
        A[m]["rescaled"] = np.zeros(n, dtype=bool)
        A[m]["R_eff"] = np.empty(n)
    task_idx = np.empty(n, dtype=np.int16)
    theta_f = {}
    for k in range(n):
        a = policy(env)
        task_idx[k] = a
        dem = env.task_mgr.get_demand_vector(env.task_names[a])
        nxt = {}
        for mi, m in enumerate(names):
            vals, set_by, cA, cF, rs, nx, reff, tm = pre_step(env, mi, m, dem[mi])
            Am = A[m]
            for f, v in zip(FIELDS, vals):
                Am[f][k] = v
            Am["set_by"][k] = set_by
            Am["clamp_MA"][k] = cA
            Am["clamp_MF"][k] = cF
            Am["rescaled"][k] = rs
            Am["R_eff"][k] = reff
            theta_f[m] = tm
            nxt[m] = nx
        env.step({"worker_0": int(a)})
        for m in names:
            s = env.states[0][m]
            got = (s["MR"], s["MA"], s["MF"])
            if any(float(x) != float(y) for x, y in zip(got, nxt[m])):
                raise RuntimeError(f"replica differs from the environment: {m}, step {k}")
    final = {m: {kk: float(v) for kk, v in env.states[0][m].items()} for m in names}
    return dict(names=names, A=A, final=final, n=n, dt=dt, task_idx=task_idx, task_names=env.task_names,
                theta_filter=theta_f)


def first_t(mask, t):
    idx = np.flatnonzero(mask)
    return None if idx.size == 0 else float(t[idx[0]])


def summarise(run_out):
    names, A, final, n, dt = run_out["names"], run_out["A"], run_out["final"], run_out["n"], run_out["dt"]
    t = np.arange(n) * dt
    tg = np.arange(n + 1) * dt
    out = {}
    for m in names:
        Am = A[m]
        th = THETA[m]
        mf = np.append(Am["MF"], final[m]["MF"])  # state grid t = j*dt, j = 0..n
        mr = np.append(Am["MR"], final[m]["MR"])
        inf = Am["ub_ecbf"] < 0.0
        k_inf = int(np.flatnonzero(inf)[0]) if inf.any() else None
        jp = int(np.argmax(mf))
        above_post = int((mf[1:] > th).sum())
        out[m] = dict(
            ceiling=th, theta_used_by_filter=run_out["theta_filter"][m],
            MR0=float(Am["MR"][0]), MA0=float(Am["MA"][0]), MF0=float(Am["MF"][0]),
            h0=float(th - Am["MF"][0]), psi1_0=float(Am["psi1"][0]),
            R_eff_values=sorted({float(x) for x in np.unique(Am["R_eff"])}),
            first_infeasible_t=None if k_inf is None else float(t[k_inf]),
            at_first_infeasible=None if k_inf is None else {
                f: float(Am[f][k_inf]) for f in ("MA", "MF", "psi1", "ub_ecbf", "ub_cbf", "C_nom")},
            first_psi1_negative_t=first_t(Am["psi1"] < 0.0, t),
            first_above_ceiling_t=first_t(mf > th, tg),
            first_above_ceiling_tol1e6_t=first_t(mf > th + 1e-6, tg),
            peak_MF=float(mf[jp]), peak_t=float(tg[jp]),
            steps_above_ceiling=above_post, time_above_ceiling_s=above_post * dt,
            infeasible_steps=int(inf.sum()),
            infeasible_while_working=int((inf & (Am["C_nom"] > 0)).sum()),
            min_ub_ecbf=float(Am["ub_ecbf"].min()), min_ub_cbf=float(Am["ub_cbf"].min()),
            min_psi1=float(Am["psi1"].min()), min_MR=float(mr.min()),
            set_by={SET_BY[i]: int((Am["set_by"] == i).sum()) for i in range(5) if (Am["set_by"] == i).any()},
            clamp_MA=int(Am["clamp_MA"].sum()), clamp_MF=int(Am["clamp_MF"].sum()), rescaled=int(Am["rescaled"].sum()),
        )
    post_ok = np.ones(n, dtype=bool)
    for m in names:
        mf = np.append(A[m]["MF"], final[m]["MF"])
        post_ok &= mf[1:] <= THETA[m]
    out["_safety_rate"] = float(post_ok.mean())
    return out


def fmt(x, nd=1):
    return "--" if x is None else f"{x:.{nd}f}"


# ================================================================ main case
env0 = make_env("on", 1.0, 480)
TASK = {tn: i for i, tn in enumerate(env0.task_names)}
heavy = lambda env: TASK["heavy_lift"]  # noqa: E731
DEM = {m: float(x) for m, x in zip(env0.muscle_names, env0.task_mgr.get_demand_vector("heavy_lift"))}

say("Replay of constant heavy lifting, one worker, filter on.")
say(f"numpy {np.__version__}; repository folder {os.path.basename(ROOT)}; config hcmarl_full_config.yaml")
say(f"ceilings {THETA}")
say(f"gains alpha1 {EC['alpha1']}, alpha2 {EC['alpha2']}, alpha3 {EC['alpha3']}; dt {ENV['dt']}; steps {ENV['max_steps']}")
say(f"heavy_lift target loads {DEM}")

R1 = run(heavy, "on", 1.0)
names = R1["names"]
S1 = summarise(R1)
say(f"\nReplica check passed: at all {R1['n']} steps and for all six muscles, the repeated Euler update "
    "gives exactly the environment's next state.")

say("\n=== A. Initial conditions and switching rule, read from the code ===")
for m in names:
    s = S1[m]
    say(f"{m:9s} MR {s['MR0']:.0f}, MA {s['MA0']:.0f}, MF {s['MF0']:.0f}; h(0) = theta = {s['h0']:.2f}; "
        f"psi1(0) = alpha1*theta = {s['psi1_0']:.4f}; theta used by filter {s['theta_used_by_filter']:.2f}; "
        f"R_eff over the episode {s['R_eff_values']}")

say("\n=== B. Constant heavy lifting, filter on, dt = 1 s ===")
say("'1st b_ECBF<0' = first t whose state gives a negative ECBF bound (the drive is then set to zero).")
say("'1st MF>ceil' = first t at which MF(t) is above the ceiling.")
say(f"{'muscle':9s} {'ceil':>5s} {'TL':>5s} {'1st b_ECBF<0':>12s} {'1st psi1<0':>10s} {'1st MF>ceil':>11s} "
    f"{'peak MF':>8s} {'at t':>5s} {'s above':>7s} {'neg. bound steps':>16s} {'min b_CBF':>9s}")
for m in names:
    s = S1[m]
    say(f"{m:9s} {s['ceiling']:5.2f} {DEM[m]:5.2f} {fmt(s['first_infeasible_t'], 0):>12s} "
        f"{fmt(s['first_psi1_negative_t'], 0):>10s} {fmt(s['first_above_ceiling_t'], 0):>11s} {s['peak_MF']:8.3f} "
        f"{s['peak_t']:5.0f} {s['time_above_ceiling_s']:7.0f} {s['infeasible_steps']:16d} {s['min_ub_cbf']:9.4f}")
say(f"steps free of violations (state after each step): {100 * S1['_safety_rate']:.1f}%  (paper, Section VII-D: 21%)")

say("\nState at the first step with a negative ECBF bound (values before the step):")
for m in names:
    s = S1[m]
    if s["first_infeasible_t"] is not None:
        v = s["at_first_infeasible"]
        say(f"{m:9s} t {s['first_infeasible_t']:.0f}: MA {v['MA']:.4f}, MF {v['MF']:.4f}, h {s['ceiling'] - v['MF']:.4f}, "
            f"psi1 {v['psi1']:.5f}, b_ECBF {v['ub_ecbf']:.6f}, b_CBF {v['ub_cbf']:.4f}, C_nom {v['C_nom']:.4f}")

say("\nWhat set the drive at each of the 480 steps (nominal = demand passed unchanged; ecbf or cbf = that bound "
    "clipped it; fallback = a bound was negative, so the drive was set to zero):")
for m in names:
    say(f"{m:9s} {S1[m]['set_by']}")

say("\nState corrections over the 480 steps (clamp of MA or MF at zero; rescaling when MR < 0):")
for m in names:
    s = S1[m]
    say(f"{m:9s} clamp MA {s['clamp_MA']}, clamp MF {s['clamp_MF']}, rescaled {s['rescaled']}, min MR {s['min_MR']:.4f}")

with open(os.path.join(OUT, "heavy_lift_dt1_per_step.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["muscle", "t_s", "MR", "MA", "MF", "h", "psi1", "b_ECBF", "b_CBF", "C_nom", "C", "set_by",
                "clamp_MA", "clamp_MF", "rescaled"])
    for m in names:
        Am = R1["A"][m]
        for k in range(R1["n"]):
            w.writerow([m, k, *(f"{Am[f][k]:.10f}" for f in ("MR", "MA", "MF")), f"{THETA[m] - Am['MF'][k]:.10f}",
                        *(f"{Am[f][k]:.10f}" for f in ("psi1", "ub_ecbf", "ub_cbf", "C_nom", "C")),
                        SET_BY[Am["set_by"][k]], int(Am["clamp_MA"][k]), int(Am["clamp_MF"][k]), int(Am["rescaled"][k])])
        fm = R1["final"][m]
        w.writerow([m, R1["n"], f"{fm['MR']:.10f}", f"{fm['MA']:.10f}", f"{fm['MF']:.10f}", f"{THETA[m] - fm['MF']:.10f}",
                    "", "", "", "", "", "", "", "", ""])
np.savez_compressed(os.path.join(OUT, "traj_dt1.npz"),
                    **{f"{m}_{f}": R1["A"][m][f] for m in names for f in FIELDS},
                    **{f"{m}_final_MF": np.array([R1["final"][m]["MF"]]) for m in names})

# ================================================================ filter off, same task
ROFF = run(heavy, "off", 1.0)
S_off = summarise(ROFF)
say("\n=== C. Same task with the filter off, dt = 1 s (for comparison) ===")
for m in names:
    s = S_off[m]
    say(f"{m:9s} 1st MF>ceil {fmt(s['first_above_ceiling_t'], 0):>4s}  peak {s['peak_MF']:.3f} at {s['peak_t']:.0f}  "
        f"s above {s['time_above_ceiling_s']:.0f}  rescaled {s['rescaled']}  clamps {s['clamp_MA'] + s['clamp_MF']}")
say(f"steps free of violations: {100 * S_off['_safety_rate']:.1f}%")
np.savez_compressed(os.path.join(OUT, "traj_off_dt1.npz"),
                    **{f"{m}_MF": np.append(ROFF["A"][m]["MF"], ROFF["final"][m]["MF"]) for m in names})
del ROFF

# ================================================================ step size
say("\n=== D. Step-size sensitivity: constant heavy lifting, filter on, 480 s ===")
say("Times in seconds. '1st MF>ceil' uses the state grid t = j*dt.")
SWEEP = [1.0, 0.5, 0.25, 0.1, 0.05, 0.01, 0.001]
sweep = {}
for dt in SWEEP:
    Rd = run(heavy, "on", dt)
    sweep[dt] = summarise(Rd)
    if dt in (0.1, 0.01):
        stride = int(round(1.0 / dt))
        np.savez_compressed(os.path.join(OUT, f"traj_dt{dt}.npz"),
                            **{f"{m}_{f}": Rd["A"][m][f][::stride] for m in names for f in FIELDS})
    del Rd
say(f"{'muscle':9s} {'dt':>6s} {'1st b_ECBF<0':>12s} {'1st MF>ceil':>11s} {'peak MF':>8s} {'s above':>8s} "
    f"{'neg. bound s':>12s} {'rescaled':>8s} {'clamps':>6s}")
for m in names:
    for dt in SWEEP:
        s = sweep[dt][m]
        say(f"{m:9s} {dt:6.3f} {fmt(s['first_infeasible_t'], 3):>12s} {fmt(s['first_above_ceiling_t'], 3):>11s} "
            f"{s['peak_MF']:8.4f} {s['time_above_ceiling_s']:8.2f} {s['infeasible_steps'] * dt:12.2f} "
            f"{s['rescaled']:8d} {s['clamp_MA'] + s['clamp_MF']:6d}")
for dt in SWEEP:
    say(f"dt {dt:6.3f}: steps free of violations {100 * sweep[dt]['_safety_rate']:.1f}%")

# ================================================================ continuous-time reference
say("\n=== E. Continuous-time reference: scipy solve_ivp, RK45, rtol 1e-10, atol 1e-12, max step 0.01 s ===")
say("Same vector field, with C = max(0, min(C_nom, b_ECBF, b_CBF)). No clamps or rescaling.")
from scipy.integrate import solve_ivp  # noqa: E402

ref = {}
for mi, m in enumerate(names):
    F, R = OVERRIDE[m]["F"], OVERRIDE[m]["R"]
    eF, a1, a2, a3, tm = env0._ecbf_cache[0][mi]
    TL = DEM[m]

    def bounds(y, eF=eF, a1=a1, a2=a2, a3=a3, tm=tm, R=R):
        MA, MF = y
        psi1 = (-eF * MA + R * MF) + a1 * (tm - MF)
        ub_e = (eF**2 * MA + R * eF * MA - R**2 * MF + a1 * (-eF * MA + R * MF) + a2 * psi1) / eF
        ub_c = R * MF + a3 * (1.0 - MA - MF)
        return psi1, ub_e, ub_c

    def f(t, y, F=F, R=R, TL=TL, bounds=bounds):
        MA, MF = y
        _, ub_e, ub_c = bounds(y)
        C = max(0.0, min(max(TL - MA, 0.0), ub_e, ub_c))
        return [C - F * MA, F * MA - R * MF]

    def ev_inf(t, y, bounds=bounds):
        return bounds(y)[1]

    def ev_psi(t, y, bounds=bounds):
        return bounds(y)[0]

    def ev_cross(t, y, th=THETA[m]):
        return y[1] - th

    ev_inf.direction, ev_psi.direction, ev_cross.direction = -1, -1, 1
    sol = solve_ivp(f, (0.0, HORIZON), [0.0, 0.0], method="RK45", rtol=1e-10, atol=1e-12, max_step=0.01,
                    events=(ev_inf, ev_psi, ev_cross), dense_output=True)
    tt = np.linspace(0, HORIZON, 480001)
    yy = sol.sol(tt)
    mf = yy[1]
    ref[m] = dict(first_infeasible_t=float(sol.t_events[0][0]) if len(sol.t_events[0]) else None,
                  first_psi1_negative_t=float(sol.t_events[1][0]) if len(sol.t_events[1]) else None,
                  first_above_ceiling_t=float(sol.t_events[2][0]) if len(sol.t_events[2]) else None,
                  peak_MF=float(mf.max()), peak_t=float(tt[mf.argmax()]),
                  time_above_ceiling_s=float((mf[1:] > THETA[m]).sum() * (tt[1] - tt[0])),
                  min_MR=float((1 - yy[0] - yy[1]).min()), status=int(sol.status))
    s = ref[m]
    say(f"{m:9s} 1st b_ECBF<0 {fmt(s['first_infeasible_t'], 2):>7s}  1st psi1<0 {fmt(s['first_psi1_negative_t'], 2):>7s}  "
        f"1st MF>ceil {fmt(s['first_above_ceiling_t'], 2):>7s}  peak {s['peak_MF']:.4f} at {s['peak_t']:.1f}  "
        f"s above {s['time_above_ceiling_s']:.1f}  min MR {s['min_MR']:.4f}")

# ================================================================ switching: Rule A
say("\n=== F. Switching between work and rest: Rule A (heavy lift, margin 0.01), filter on, dt = 1 s ===")


def rule_a(env):
    st = env.states[0]
    if any(st[m]["MF"] > THETA[m] - 0.01 for m in env.muscle_names):
        return TASK["rest"]
    return TASK["heavy_lift"]


RA = run(rule_a, "on", 1.0)
SA = summarise(RA)
tk = RA["task_idx"]
rest = tk == TASK["rest"]
w2r = int((~rest[:-1] & rest[1:]).sum())
r2w = int((rest[:-1] & ~rest[1:]).sum())
say(f"rest steps {int(rest.sum())} of {RA['n']}; switches work->rest {w2r}, rest->work {r2w}; replica check passed")
say(f"steps free of violations {100 * SA['_safety_rate']:.1f}% (paper, Table 9: 1.000)")
say(f"{'muscle':9s} {'neg. bound, working':>19s} {'min psi1':>9s} {'psi1<0 steps':>12s} {'peak MF':>8s} {'ceil':>5s} "
    f"{'s above':>7s} {'largest psi1 drop at rest->work':>31s}")
for m in names:
    Am = RA["A"][m]
    ps = Am["psi1"]
    drops = [ps[k - 1] - ps[k] for k in range(1, RA["n"]) if rest[k - 1] and not rest[k]]
    s = SA[m]
    say(f"{m:9s} {s['infeasible_while_working']:19d} {s['min_psi1']:9.5f} {int((ps < 0).sum()):12d} "
        f"{s['peak_MF']:8.3f} {s['ceiling']:5.2f} {s['time_above_ceiling_s']:7.0f} "
        f"{(max(drops) if drops else float('nan')):31.5f}")

json.dump(dict(numpy=np.__version__, heavy_lift_targets=DEM, constant_heavy_dt1=S1, filter_off_dt1=S_off,
               sweep={str(k): v for k, v in sweep.items()}, continuous_reference=ref, rule_a_dt1=SA),
          open(os.path.join(OUT, "summary.json"), "w"), indent=1)
say(f"\nWritten to {OUT}: report.txt, summary.json, heavy_lift_dt1_per_step.csv, traj_*.npz")
LOG.close()

"""Check: is the filter feasible and safe when alpha1 <= F + R for every muscle? (Section VII-D)

Constant heavy lifting, one worker, filter on, HC-MARL configuration except alpha1.
Reports, per muscle: steps with a negative ECBF bound, steps with psi1 < 0, peak MF
versus the ceiling, and the delivered share of the demanded activation.

Usage: python -I gain_check.py <repository root>
"""
import os
import sys

import yaml

ROOT = os.path.abspath(sys.argv[1])
sys.path.insert(0, ROOT)
from hcmarl.envs.pettingzoo_wrapper import WarehousePettingZoo  # noqa: E402

cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "hcmarl_full_config.yaml")))
E, EC = cfg["environment"], cfg["ecbf"]
TH = dict(E["theta_max"])
OV = {m: {k: v for k, v in p.items() if k in ("F", "R", "r")} for m, p in E["muscle_groups"].items()}
print("F + R per muscle:", {m: round(p["F"] + p["R"], 5) for m, p in OV.items()},
      "| largest R:", max(p["R"] for p in OV.values()))


def run(alpha1, dt, task="heavy_lift"):
    n = int(round(480 / dt))
    env = WarehousePettingZoo(n_workers=1, max_steps=n, theta_max=TH, ecbf_mode="on", action_mode="discrete",
                              disagreement_type="divergent", kappa=E["kappa"], dt=dt, muscle_params_override=OV,
                              ecbf_alpha1=alpha1, ecbf_alpha2=EC["alpha2"], ecbf_alpha3=EC["alpha3"])
    env.reset()
    a = env.task_names.index(task)
    dem = env.task_mgr.get_demand_vector(task)
    neg_b = {m: 0 for m in env.muscle_names}
    neg_p = {m: 0 for m in env.muscle_names}
    peak = {m: 0.0 for m in env.muscle_names}
    demanded = delivered = 0.0
    for _ in range(n):
        for mi, m in enumerate(env.muscle_names):
            s = env.states[0][m]
            MA, MF = s["MA"], s["MF"]
            eF, a1, a2, a3, tm = env._ecbf_cache[0][mi]
            R = env.muscle_params[m]["R"]
            psi1 = (-eF * MA + R * MF) + a1 * (tm - MF)
            b = (eF**2 * MA + R * eF * MA - R**2 * MF + a1 * (-eF * MA + R * MF) + a2 * psi1) / eF
            neg_b[m] += b < 0
            neg_p[m] += psi1 < 0
        env.step({"worker_0": a})
        for mi, m in enumerate(env.muscle_names):
            st = env.states[0][m]
            peak[m] = max(peak[m], st["MF"])
            demanded += float(dem[mi])
            delivered += min(st["MA"], float(dem[mi]))
    return neg_b, neg_p, peak, delivered / demanded


for alpha1, dt in ((0.05, 1.0), (0.006, 1.0), (0.006, 0.01)):
    nb, npsi, pk, deliv = run(alpha1, dt)
    print(f"\nalpha1 {alpha1}, dt {dt}: delivered share {100 * deliv:.0f}%")
    for m in nb:
        print(f"  {m:9s} negative-bound steps {nb[m]:6d}  psi1<0 steps {npsi[m]:6d}  peak MF {pk[m]:.4f}  "
              f"ceiling {TH[m]:.2f}  {'ABOVE' if pk[m] > TH[m] + 1e-9 else 'below'}")

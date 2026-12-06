"""Episode reward (x6 workers) of fixed policies at two filter gains (Section VII-D).
Usage: python -I gain_reward_check.py <repository root>
"""
import os, sys
import yaml
ROOT = os.path.abspath(sys.argv[1]); sys.path.insert(0, ROOT)
from hcmarl.envs.pettingzoo_wrapper import WarehousePettingZoo  # noqa: E402
cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "hcmarl_full_config.yaml")))
E, EC = cfg["environment"], cfg["ecbf"]
TH = dict(E["theta_max"])
OV = {m: {k: v for k, v in p.items() if k in ("F", "R", "r")} for m, p in E["muscle_groups"].items()}

def episode(alpha1, policy):
    env = WarehousePettingZoo(n_workers=1, max_steps=480, theta_max=TH, ecbf_mode="on", action_mode="discrete",
                              disagreement_type="divergent", kappa=E["kappa"], dt=1.0, muscle_params_override=OV,
                              ecbf_alpha1=alpha1, ecbf_alpha2=EC["alpha2"], ecbf_alpha3=EC["alpha3"])
    env.reset(); total = 0.0; safe = 0; dem = dlv = 0.0; rest = 0
    for _ in range(480):
        a = policy(env)
        task = env.task_names[a]
        _, rw, _, _, _ = env.step({"worker_0": a})
        total += rw["worker_0"]
        st = env.states[0]
        safe += all(st[m]["MF"] <= TH[m] for m in env.muscle_names)
        if task == "rest":
            rest += 1
        else:
            tl = env.task_mgr.get_demand_vector(task)
            dem += float(tl.sum()); dlv += sum(min(st[m]["MA"], float(tl[i])) for i, m in enumerate(env.muscle_names))
    return 6 * total, safe / 480, dlv / dem if dem else float("nan"), rest / 480

env0 = WarehousePettingZoo(n_workers=1)
T = {t: i for i, t in enumerate(env0.task_names)}
heavy = lambda env: T["heavy_lift"]
def rule(task, margin):
    return lambda env: T["rest"] if any(env.states[0][m]["MF"] > TH[m] - margin for m in env.muscle_names) else T[task]
for a1 in (0.05, 0.006):
    for name, pol in (("constant heavy lifting", heavy), ("Rule A (heavy lift, margin 0.01)", rule("heavy_lift", 0.01))):
        r, s, d, rr = episode(a1, pol)
        print(f"alpha1 {a1:<5} {name:33s} reward x6 {r:10.1f}  safety {s:.3f}  delivered {100*d:3.0f}%  rest {100*rr:4.1f}%")

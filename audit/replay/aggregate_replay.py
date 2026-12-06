"""Aggregate the replay output.

Usage: python -I aggregate_replay.py <replay out dir> [<repo root with artifacts/>]

Reads <out dir>/episodes_*.csv. Writes
  <out dir>/runs.csv      one row per run and condition: means over the replayed episodes;
  <out dir>/methods.csv   one row per configuration and condition: mean, SD, min and max over seeds
                          of the per-run means.
If the repository root is given, it also writes <out dir>/check_against_logs.csv, which compares
each as-trained replay with the last 500 episodes of the released training log (the final window of the paper) of the same run.
"""
import csv
import math
import os
import statistics as st
import sys

OUT = os.path.abspath(sys.argv[1])
REPO = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else None

rows = []
for fn in sorted(os.listdir(OUT)):
    if fn.startswith("episodes_") and fn.endswith(".csv"):
        rows += list(csv.DictReader(open(os.path.join(OUT, fn))))
META = ["group", "name", "seed", "method", "trained_filter", "filter", "as_trained"]
NUM = [c for c in rows[0].keys() if c not in META + ["episode"]]

by_run = {}
for r in rows:
    by_run.setdefault(tuple(r[c] for c in META), []).append(r)

seen = set()
for k, rr in by_run.items():
    eps = sorted(int(r["episode"]) for r in rr)
    if eps != list(range(len(eps))):
        sys.exit(f"episodes are not 0..n-1 for {k}: {eps}")


def fmean(vals):
    vals = [v for v in vals if not math.isnan(v)]
    return st.mean(vals) if vals else float("nan")


run_rows = []
for k, rr in sorted(by_run.items(), key=lambda kv: (kv[0][0], kv[0][1], int(kv[0][2]), kv[0][5])):
    d = dict(zip(META, k))
    d["episodes"] = len(rr)
    for c in NUM:
        d[c] = fmean([float(r[c]) for r in rr])
    # ratios of sums over the replayed episodes
    tot = lambda c: sum(float(r[c]) for r in rr)
    d["delivered_share"] = tot("delivered") / tot("demanded") if tot("demanded") > 0 else float("nan")
    d["drive_share"] = tot("filtered_drive") / tot("nominal_drive") if tot("nominal_drive") > 0 else float("nan")
    d["rest_share"] = tot("rest_steps") / tot("worker_steps")
    d["clipped_share"] = (tot("clipped_muscle_steps") / tot("working_muscle_steps")
                          if tot("working_muscle_steps") > 0 else float("nan"))
    d["work_steps_with_clip_share"] = (tot("work_steps_with_clip") / tot("work_steps")
                                       if tot("work_steps") > 0 else float("nan"))
    d["viol_share_of_work_steps"] = (tot("viol_worker_steps_work") / tot("work_steps")
                                     if tot("work_steps") > 0 else float("nan"))
    d["viol_share_of_rest_steps"] = (tot("viol_worker_steps_rest") / tot("rest_steps")
                                     if tot("rest_steps") > 0 else float("nan"))
    d["reward_sd_over_episodes"] = st.pstdev([float(r["reward"]) for r in rr])
    run_rows.append(d)
RUN_COLS = META + ["episodes"] + NUM + ["rest_share", "clipped_share", "work_steps_with_clip_share",
                                         "viol_share_of_work_steps", "viol_share_of_rest_steps",
                                         "reward_sd_over_episodes"]
with open(os.path.join(OUT, "runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=RUN_COLS)
    w.writeheader()
    w.writerows(run_rows)

by_cfg = {}
for d in run_rows:
    by_cfg.setdefault((d["group"], d["name"], d["method"], d["trained_filter"], d["filter"], d["as_trained"]), []).append(d)
VAL = [c for c in RUN_COLS if c not in META + ["episodes"]]
with open(os.path.join(OUT, "methods.csv"), "w", newline="") as f:
    cols = ["group", "name", "method", "trained_filter", "filter", "as_trained", "seeds"]
    for c in VAL:
        cols += [c + "_mean", c + "_sd", c + "_min", c + "_max"]
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for k, dd in sorted(by_cfg.items()):
        o = dict(zip(cols[:6], k))
        o["seeds"] = len(dd)
        for c in VAL:
            v = [d[c] for d in dd if not math.isnan(d[c])]
            o[c + "_mean"] = st.mean(v) if v else float("nan")
            o[c + "_sd"] = st.stdev(v) if len(v) > 1 else 0.0 if v else float("nan")
            o[c + "_min"] = min(v) if v else float("nan")
            o[c + "_max"] = max(v) if v else float("nan")
        w.writerow(o)

print(f"{len(rows)} episodes, {len(run_rows)} run-conditions, {len(by_cfg)} configuration-conditions")

if REPO:
    out = []
    for d in run_rows:
        if d["as_trained"] != "1" or d["group"] not in ("exp1", "exp2"):
            continue
        p = os.path.join(REPO, "artifacts", d["group"], d["name"], "seed_" + d["seed"], "training_log.csv")
        log = list(csv.DictReader(open(p)))[-500:]
        g = lambda c: st.mean(float(r[c]) for r in log)
        out.append(dict(group=d["group"], name=d["name"], seed=d["seed"],
                        replay_reward=d["reward"], log_reward=g("cumulative_reward"),
                        replay_work_steps=d["work_steps"], log_work_steps=g("tasks_completed"),
                        replay_safety=d["safety_rate"], log_safety=g("safety_rate"),
                        replay_peak=d["peak_fatigue"], log_peak=g("peak_fatigue"),
                        replay_clipped=d["clipped_muscle_steps"], log_clipped=g("ecbf_interventions"),
                        replay_viol_worker_steps=d["viol_worker_steps_work"] + d["viol_worker_steps_rest"],
                        log_viol_worker_steps=g("cumulative_cost")))
    with open(os.path.join(OUT, "check_against_logs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"check_against_logs.csv: {len(out)} as-trained runs")

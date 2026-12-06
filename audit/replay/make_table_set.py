"""Build the replay set of the 40 CPU runs that the tables of the paper use.

Usage: python -I make_table_set.py <replay_resub dir> <replay_resub2 dir> <out dir>

The tables use, for seed 0 of corrected Shielded-MAPPO and corrected MAPPO-Lag, the repeats with one
thread (3 Dec 2026), so that all 40 runs of the tables ran with one thread. This script copies the
per-episode rows of replay_resub, removes the rows of these two seed-0 runs, and adds the rows of the
two repeats from replay_resub2 under the group and name of the corrected runs. Then run
aggregate_replay.py on <out dir>.
"""
import csv, glob, os, sys
A, B, OUT = (os.path.abspath(a) for a in sys.argv[1:4])
SWAP = {"shielded_mappo_corrected_seed0_one_thread": "shielded_mappo_corrected",
        "mappo_lag_corrected_seed0_one_thread": "mappo_lag_corrected"}
os.makedirs(OUT, exist_ok=True)
rows, header = [], None
for f in sorted(glob.glob(os.path.join(A, "episodes_*.csv"))):
    rr = list(csv.DictReader(open(f)))
    header = header or list(rr[0].keys())
    rows += [r for r in rr if not (r["name"] in SWAP.values() and r["seed"] == "0")]
removed = sum(1 for f in glob.glob(os.path.join(A, "episodes_*.csv")) for r in csv.DictReader(open(f))) - len(rows)
added = 0
for f in sorted(glob.glob(os.path.join(B, "episodes_*.csv"))):
    for r in csv.DictReader(open(f)):
        if r["name"] in SWAP:
            assert list(r.keys()) == header and r["seed"] == "0"
            r["group"], r["name"] = "resub", SWAP[r["name"]]
            rows.append(r); added += 1
with open(os.path.join(OUT, "episodes_0.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=header); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} episode rows; {removed} removed; {added} added")

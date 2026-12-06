"""Write the manifest of the runs made after the IPPO correction (3 Dec 2026).

Usage: python -I make_manifest_runs2.py <repo root with both patches> <dir with <tag>_seed_<k>/ folders> <out.tsv>

Runs: corrected IPPO (ten seeds), and seed 0 of corrected Shielded-MAPPO and corrected MAPPO-Lag
run again with one thread. The configuration is read from the repository's config/ folder; the
script checks that its values equal the copy that each run saved.
"""
import os, sys, yaml
repo, runs, out = (os.path.abspath(a) for a in sys.argv[1:4])
TAGS = {  # tag: (name in the tables, method, config file, seeds)
    "ippo_corrected": ("ippo_corrected", "ippo", "ippo_config.yaml", range(10)),
    "shielded_mappo_t1": ("shielded_mappo_corrected_seed0_one_thread", "shielded_mappo", "shielded_mappo_config.yaml", [0]),
    "mappo_lag_t1": ("mappo_lag_corrected_seed0_one_thread", "mappo_lag", "mappo_lag_config.yaml", [0]),
}
INJECTED = ("mmicrl_results", "welfare_type", "allocation_interval", "action_mode")
rows = ["group\tname\tseed\tmethod\tconfig\tcheckpoint\trun_state"]
missing = diffs = 0
for tag, (name, method, cfgfile, seeds) in TAGS.items():
    cfg_path = os.path.join(repo, "config", cfgfile)
    base = {k: v for k, v in yaml.safe_load(open(cfg_path)).items() if k not in INJECTED}
    for s in seeds:
        d = os.path.join(runs, f"{tag}_seed_{s}")
        paths = [cfg_path, os.path.join(d, "checkpoint_final.pt"), os.path.join(d, "run_state.pt")]
        if not all(os.path.isfile(p) for p in paths):
            missing += 1
            print("missing", tag, s)
            continue
        saved = {k: v for k, v in yaml.safe_load(open(os.path.join(d, "config.yaml"))).items() if k not in INJECTED}
        if saved != base:
            diffs += 1
            print("DIFFERENT", tag, s, [k for k in sorted(set(saved) | set(base)) if saved.get(k) != base.get(k)])
        rows.append("\t".join(["resub2", name, str(s), method] + paths))
open(out, "w").write("\n".join(rows) + "\n")
print(len(rows) - 1, "runs;", missing, "missing;", diffs, "with a configuration that differs from the repository file")

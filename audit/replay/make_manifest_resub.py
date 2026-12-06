"""Write the manifest of the 40 new CPU runs (corrected Shielded-MAPPO and MAPPO-Lag, the MAPPO control,
and IPPO before its correction).

Usage: python -I make_manifest_resub.py <patched repo root> <dir with <tag>_seed_<k>/ folders> <out.tsv>

Each run folder holds checkpoint_final.pt, run_state.pt and the config.yaml that the run saved.
The configuration is read from the repository's config/ folder (key order matters for
Shielded-MAPPO); the script checks that its values equal the saved copy.
"""
import os, sys, yaml
repo, runs, out = (os.path.abspath(a) for a in sys.argv[1:4])
TAGS = {  # tag: (name in the tables, method, config file)
    "shielded_mappo": ("shielded_mappo_corrected", "shielded_mappo", "shielded_mappo_config.yaml"),
    "mappo_lag": ("mappo_lag_corrected", "mappo_lag", "mappo_lag_config.yaml"),
    "ippo": ("ippo", "ippo", "ippo_config.yaml"),
    "mappo_cpu": ("mappo_cpu", "mappo", "mappo_config.yaml"),
}
INJECTED = ("mmicrl_results", "welfare_type", "allocation_interval", "action_mode")
rows = ["group\tname\tseed\tmethod\tconfig\tcheckpoint\trun_state"]
missing = diffs = 0
for tag, (name, method, cfgfile) in TAGS.items():
    cfg_path = os.path.join(repo, "config", cfgfile)
    base = {k: v for k, v in yaml.safe_load(open(cfg_path)).items() if k not in INJECTED}
    for s in range(10):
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
        rows.append("\t".join(["resub", name, str(s), method] + paths))
open(out, "w").write("\n".join(rows) + "\n")
print(len(rows) - 1, "runs;", missing, "missing;", diffs, "with a configuration that differs from the repository file")

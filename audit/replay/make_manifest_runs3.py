"""Write the manifest of the runs of 4 Dec 2026 (design rules, single-worker control, CPU reference).

Usage: python -I make_manifest_runs3.py <repo root with the three patches> <dir with <tag>_seed_<k>/ folders> <out.tsv>

Runs: the filter-on configuration trained under design rule 1, under design rule 2 and under both;
MAPPO with the filter off trained under design rule 1; the unchanged no-MMICRL configuration on CPU;
MAPPO with one worker, with 4,167 and with 25,002 episodes. The configuration is read from the
repository's config/ folder; the script checks that its values equal the copy that each run saved.
Sets that are not present in the folder are listed and skipped.
"""
import os, sys, yaml
repo, runs, out = (os.path.abspath(a) for a in sys.argv[1:4])
TAGS = {  # tag: (name in the tables, method, config file)
    "rule1_on": ("rule1_filter_on", "hcmarl", "rule1_filter_on_config.yaml"),
    "rule2_on": ("rule2_filter_on", "hcmarl", "rule2_filter_on_config.yaml"),
    "rules12_on": ("rules12_filter_on", "hcmarl", "rules12_filter_on_config.yaml"),
    "rule1_mappo": ("rule1_mappo", "mappo", "rule1_mappo_config.yaml"),
    "nommicrl_cpu": ("no_mmicrl_cpu", "hcmarl", "ablation_no_mmicrl.yaml"),
    "single": ("single_worker", "mappo", "single_worker_mappo_config.yaml"),
    "single_long": ("single_worker_long", "mappo", "single_worker_mappo_long_config.yaml"),
}
INJECTED = ("mmicrl_results", "welfare_type", "allocation_interval", "action_mode")
rows = ["group\tname\tseed\tmethod\tconfig\tcheckpoint\trun_state"]
missing = diffs = 0
absent = []
for tag, (name, method, cfgfile) in TAGS.items():
    if not any(os.path.isdir(os.path.join(runs, f"{tag}_seed_{s}")) for s in range(10)):
        absent.append(tag)
        continue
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
        rows.append("\t".join(["resub3", name, str(s), method] + paths))
open(out, "w").write("\n".join(rows) + "\n")
print(len(rows) - 1, "runs;", missing, "missing;", diffs, "with a configuration that differs from the repository file;",
      "sets not present:", ", ".join(absent) if absent else "none")

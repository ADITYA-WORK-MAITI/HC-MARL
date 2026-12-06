"""Write the manifest of the 110 released runs and of the four fixed rules.

Usage: python -I make_manifest.py <repo root> <checkpoint dir> <out.tsv>

The configuration of each run is read from the repository's config/ folder, not from the
config.yaml that the run saved. The saved copy sorts its keys alphabetically, and Shielded-MAPPO
reads the order of the muscles and tasks from the configuration. The script checks that the two
files hold the same values.
"""
import os, sys, yaml
repo, ck, out = (os.path.abspath(a) for a in sys.argv[1:4])
CONFIG = {
    ("exp1", "hcmarl"): "hcmarl_full_config.yaml", ("exp1", "mappo"): "mappo_config.yaml",
    ("exp1", "mappo_lag"): "mappo_lag_config.yaml", ("exp1", "happo"): "happo_config.yaml",
    ("exp1", "shielded_mappo"): "shielded_mappo_config.yaml",
    ("exp2", "hcmarl_anchor"): "hcmarl_full_config.yaml",
    ("exp2", "ablation_no_ecbf"): "ablation_no_ecbf.yaml", ("exp2", "ablation_no_nswf"): "ablation_no_nswf.yaml",
    ("exp2", "ablation_no_divergent"): "ablation_no_divergent.yaml",
    ("exp2", "ablation_no_reperfusion"): "ablation_no_reperfusion.yaml",
    ("exp2", "ablation_no_mmicrl"): "ablation_no_mmicrl.yaml",
}
INJECTED = ("mmicrl_results", "welfare_type", "allocation_interval", "action_mode")
rows = ["group\tname\tseed\tmethod\tconfig\tcheckpoint\trun_state"]
diffs = 0
for grp in ("exp1", "exp2"):
    for name in sorted(os.listdir(os.path.join(ck, grp))):
        method = name if grp == "exp1" else "hcmarl"
        cfg_path = os.path.join(repo, "config", CONFIG[(grp, name)])
        base = yaml.safe_load(open(cfg_path))
        for s in range(10):
            d = os.path.join(ck, grp, name, f"seed_{s}")
            saved = yaml.safe_load(open(os.path.join(repo, "artifacts", grp, name, f"seed_{s}", "config.yaml")))
            saved_core = {k: v for k, v in saved.items() if k not in INJECTED}
            base_core = {k: v for k, v in base.items() if k not in INJECTED}
            if saved_core != base_core:
                diffs += 1
                keys = sorted(set(saved_core) | set(base_core))
                print("DIFFERENT", grp, name, s, [k for k in keys if saved_core.get(k) != base_core.get(k)])
            if (saved.get("welfare_type", "nswf") != "nswf" or saved.get("allocation_interval", 30) != 30
                    or saved.get("action_mode", "discrete") != "discrete" or base.get("action_mode", "discrete") != "discrete"):
                diffs += 1
                print("DIFFERENT injected keys", grp, name, s)
            paths = [cfg_path, os.path.join(d, "checkpoint_final.pt"), os.path.join(d, "run_state.pt")]
            for p in paths:
                assert os.path.isfile(p), p
            rows.append("\t".join([grp, name, str(s), method] + paths))
n_runs = len(rows) - 1
# The four fixed rules of the paper. They need no checkpoint. Their ceilings come from the configuration.
rule_cfg = os.path.join(repo, "config", "hcmarl_full_config.yaml")
for name, method in (("rule_A_heavy_lift_margin_0.01", "rule:heavy_lift:0.01"), ("rule_light_sort_margin_0.02", "rule:light_sort:0.02"),
                     ("constant_heavy_lift", "const:heavy_lift"), ("constant_rest", "const:rest")):
    rows.append("\t".join(["rules", name, "0", method, rule_cfg, "-", "-"]))
open(out, "w").write("\n".join(rows) + "\n")
print(n_runs, "runs;", diffs, "runs whose saved configuration differs from the repository file;", len(rows) - 1 - n_runs, "fixed-rule rows added")

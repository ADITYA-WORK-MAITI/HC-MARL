"""Run only the repaired EXP0 filter self-test (Section VII-D).

Usage: python -I exp0_fixed_run.py <patched repository copy root>
"""
import importlib.util
import os
import sys

ROOT = os.path.abspath(sys.argv[1])
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("exp0_fixed", os.path.join(ROOT, "scripts", "experiment_0_runner.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ok = mod.run_ecbf_selftest()
print(f"run_ecbf_selftest() returned {ok}")
print(open(os.path.join(ROOT, "Results 0", "Result ecbf_filter.py.txt")).read())

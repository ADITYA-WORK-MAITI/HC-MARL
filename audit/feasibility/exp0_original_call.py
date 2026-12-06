"""Show why the original EXP0 filter self-test never ran (Section VII-D).

1. Makes the exact call of the original EXP0 script for one state and prints the error.
2. Runs the original run_ecbf_selftest() from the unmodified runner and summarises its CSV.

Usage: python -I exp0_original_call.py <repository copy root>
"""
import csv
import importlib.util
import math
import os
import sys

ROOT = os.path.abspath(sys.argv[1])
sys.path.insert(0, ROOT)
from hcmarl.ecbf_filter import ECBFFilter, ECBFParams  # noqa: E402
from hcmarl.three_cc_r import SHOULDER  # noqa: E402

filt = ECBFFilter(muscle=SHOULDER, ecbf_params=ECBFParams(theta_max=0.70, alpha1=0.05, alpha2=0.05, alpha3=0.1))
try:
    filt.filter_analytical(C_nom=0.55, state=(1.0, 0.0, 0.0))  # the call in experiment_0_runner.py, line 149
    print("1. Original call: no error")
except Exception as e:  # noqa: BLE001
    print(f"1. Original call fails: {type(e).__name__}: {e}")

spec = importlib.util.spec_from_file_location("exp0_orig", os.path.join(ROOT, "scripts", "experiment_0_runner.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
ok = mod.run_ecbf_selftest()
rows = list(csv.DictReader(open(os.path.join(ROOT, "Results 0", "Result ecbf_filter.py.csv"))))
nan = sum(1 for r in rows if math.isnan(float(r["C_safe"])))
print(f"2. Original run_ecbf_selftest() returned {ok}; rows written {len(rows)}; rows with C_safe = NaN {nan}; "
      f"rows marked infeasible {sum(1 for r in rows if r['infeasible'] == 'True')}")
print("   The function returns True whatever happens, so the EXP0 master summary would list this step as OK.")

"""Is the QP-versus-analytical gap only solver tolerance? (Section VII-D)

Usage: python -I qp_gap_check.py <repository copy root>
"""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.abspath(sys.argv[1]))
from hcmarl.ecbf_filter import ECBFFilter, ECBFParams  # noqa: E402
from hcmarl.three_cc_r import SHOULDER, ThreeCCrState  # noqa: E402

warnings.simplefilter("ignore")
filt = ECBFFilter(muscle=SHOULDER, ecbf_params=ECBFParams(theta_max=0.70, alpha1=0.05, alpha2=0.05, alpha3=0.1))
TL = 0.55
gaps = {"OSQP": [], "CLARABEL": []}
for MF in np.linspace(0.0, 0.85, 18):
    for MA in np.linspace(0.0, 0.6, 7):
        MF, MA = float(MF), float(MA)
        if MA + MF > 1.0 + 1e-12:
            continue
        st = ThreeCCrState(MR=max(0.0, 1 - MA - MF), MA=MA, MF=MF)
        C_nom = max(TL - MA, 0.0)
        C_an, _ = filt.filter_analytical(st, C_nominal=C_nom, target_load=TL)
        for solver in gaps:
            C_qp, d = filt.filter(st, C_nominal=C_nom, target_load=TL, solver=solver)
            gaps[solver].append((abs(C_qp - C_an), MA, MF, C_an, C_qp, d.qp_status, d.used_fallback))
for solver, g in gaps.items():
    g.sort(reverse=True)
    print(f"{solver}: largest gap {g[0][0]:.2e}; states with gap > 1e-4: {sum(1 for x in g if x[0] > 1e-4)} of {len(g)}")
    for x in g[:3]:
        print(f"   gap {x[0]:.2e} at MA {x[1]:.2f} MF {x[2]:.2f}: analytical {x[3]:.6f}, QP {x[4]:.6f}, "
              f"status {x[5]}, fallback {x[6]}")

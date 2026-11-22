"""Apply the decision rule of ../LBF_PILOT_PLAN.md to the pilot results.

Usage: python lbf_decision.py ../runs_lbf_pilot
Prints per-method test means and PASS/FAIL; exit code 0 = pass, 1 = fail, 2 = incomplete.
"""

import glob
import json
import os
import sys

import numpy as np

METHODS = ["ricor", "hpsf", "admac", "comm_mappo", "no_comm"]
COMP = ["C1", "C2", "C3"]
ISO = ["F1", "F2", "F3", "F4", "F5", "F6"]
HELD = ["U1", "U2", "U3", "U4"]
d = sys.argv[1]
res = {m: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, f"lbf_{m}_s*.json")))] for m in METHODS}
n = {m: len(r) for m, r in res.items()}
print("runs per method:", n)
if min(n.values()) < 3:
    print("INCOMPLETE")
    sys.exit(2)


def grp(m, conds):
    per_seed = [np.mean([r["test"][c]["succ"] for c in conds]) for r in res[m]]
    return float(np.mean(per_seed)), float(np.std(per_seed, ddof=1))


print(f"{'method':<11}{'clean':>14}{'isolated':>14}{'compound':>14}{'held-out':>14}")
tab = {}
for m in METHODS:
    tab[m] = {k: grp(m, c) for k, c in [("clean", ["clean"]), ("iso", ISO), ("comp", COMP), ("held", HELD)]}
    print(f"{m:<11}" + "".join(f"{tab[m][k][0]:>8.3f}±{tab[m][k][1]:.3f}" for k in ["clean", "iso", "comp", "held"]))
c1 = tab["comm_mappo"]["clean"][0] - tab["no_comm"]["clean"][0]
best = max(tab[b]["comp"][0] for b in ["hpsf", "admac", "comm_mappo"])
c2 = tab["ricor"]["comp"][0] - best
r1, r2 = c1 >= 0.05, c2 >= 0.0
print(f"rule 1 (Comm-MAPPO - No-Comm, clean >= 0.05): {c1:+.3f} -> {'PASS' if r1 else 'FAIL'}")
print(f"rule 2 (RiCoR - best baseline, compound >= 0): {c2:+.3f} -> {'PASS' if r2 else 'FAIL'}")
print("DECISION:", "RUN FULL STUDY" if r1 and r2 else "STOP")
sys.exit(0 if r1 and r2 else 1)

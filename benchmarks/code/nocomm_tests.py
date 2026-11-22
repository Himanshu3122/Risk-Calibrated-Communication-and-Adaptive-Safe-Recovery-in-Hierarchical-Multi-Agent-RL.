"""RiCoR versus the No-Comm bound: Welch t-test, Hedges' g, Holm over the four condition groups.

Added after the follow-up studies to state precisely how RiCoR compares with not communicating.
Usage: python nocomm_tests.py RUNDIR ENV OUT.json
"""

import json
import sys

import numpy as np

from aggregate import gm, hedges_g, holm, load, welch

rundir, env, out = sys.argv[1], sys.argv[2], sys.argv[3]
runs = load(rundir)
rows = []
for g in ["clean", "iso", "comp", "held"]:
    a = [gm(runs[(env, "ricor")][s], g, "succ") for s in sorted(runs[(env, "ricor")])]
    b = [gm(runs[(env, "no_comm")][s], g, "succ") for s in sorted(runs[(env, "no_comm")])]
    rows.append(dict(group=g, ricor=100 * np.mean(a), no_comm=100 * np.mean(b), diff=100 * (np.mean(a) - np.mean(b)),
                     p=welch(a, b), g=hedges_g(a, b)))
for r, pa in zip(rows, holm([r["p"] for r in rows])):
    r["p_holm"] = float(pa)
json.dump(rows, open(out, "w"), indent=1, default=float)
for r in rows:
    print(f"{r['group']:5s} {r['ricor']:.1f} vs {r['no_comm']:.1f}  {r['diff']:+.1f}  p_holm={r['p_holm']:.3f}  g={r['g']:+.2f}")

"""Per-run convergence outcome and signed change of the validation score over the last quarter.

Usage: python conv_details.py RUNDIR OUT.json
"""

import json
import sys

from aggregate import converged, load

runs = load(sys.argv[1])
out = []
for (env, m), seeds in sorted(runs.items()):
    for s in sorted(seeds):
        ok, ch = converged(seeds[s]["val"], "succ")
        out.append(dict(env=env, method=m, seed=s, converged=ok, change_pp=100 * ch))
json.dump(out, open(sys.argv[2], "w"), indent=1)
base = ["comm_mappo", "comm_drop", "admac", "beta_rep", "hpsf"]
nc = [r for r in out if r["method"] in base and not r["converged"]]
if nc:
    a = [abs(r["change_pp"]) for r in nc]
    print(f"non-converged baseline runs: {len(nc)}, |change| {min(a):.1f}-{max(a):.1f}, "
          f"increases {sum(r['change_pp'] > 0 for r in nc)}")

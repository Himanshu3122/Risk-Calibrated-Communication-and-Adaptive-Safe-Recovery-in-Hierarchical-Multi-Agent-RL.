"""Analysis of TJ follow-up 3 (reachability shield), as fixed in ../TJ_REACH_SHIELD_PLAN.md.

Family A (30 tests, Holm): ricor_reach minus each of the five baselines, success in the four
condition groups and mean cost under compound and held-out faults.
Family B (6 tests, Holm): ricor_reach minus ricor, the same six quantities.
Also prints group means, convergence counts, and the training multiplier/CVaR per configuration.

Usage: python reach_tests.py ../runs_tj_reach OUT.json
"""

import json
import sys

import numpy as np

from aggregate import boot, converged, gm, hedges_g, holm, load, welch

runs = load(sys.argv[1])
CONFIGS = ["ricor_reach", "ricor", "oracle_reach", "hpsf", "admac", "beta_rep", "comm_mappo", "comm_drop", "no_comm"]
BASE = ["comm_mappo", "comm_drop", "admac", "beta_rep", "hpsf"]
QUANT = [("clean", "succ"), ("iso", "succ"), ("comp", "succ"), ("held", "succ"), ("comp", "cost"), ("held", "cost")]


def vals(m, g, k):
    seeds = runs[("tj", m)]
    return np.array([gm(seeds[s], g, k) for s in sorted(seeds)])


summary = {"n_runs": {m: len(runs[("tj", m)]) for m in CONFIGS}, "groups": {}, "conv": {}, "train": {}}
print("runs per config:", summary["n_runs"])
for m in CONFIGS:
    seeds = runs[("tj", m)]
    summary["conv"][m] = int(sum(converged(seeds[s]["val"], "succ")[0] for s in seeds))
    last = [seeds[s]["log"][-len(seeds[s]["log"]) // 4:] for s in seeds]
    summary["train"][m] = dict(lam=float(np.mean([l[-1]["lam"] for l in last])),
                               cvar=float(np.mean([np.mean([x["cvar"] for x in l]) for l in last])))
    row = {}
    for g, k in QUANT:
        v = vals(m, g, k)
        lo, hi = boot(v * (100 if k == "succ" else 1))
        row[f"{g}_{k}"] = dict(mean=float(v.mean() * (100 if k == "succ" else 1)), lo=float(lo), hi=float(hi))
    summary["groups"][m] = row
    print(f"{m:13s} conv {summary['conv'][m]:2d}/10 lam {summary['train'][m]['lam']:5.2f} cvar {summary['train'][m]['cvar']:6.2f} | "
          + " ".join(f"{q}:{row[q]['mean']:.2f}" for q in row))


def family(target, others):
    tests = []
    for b in others:
        for g, k in QUANT:
            a, c = vals(target, g, k), vals(b, g, k)
            sc = 100 if k == "succ" else 1
            tests.append(dict(b=b, group=g, metric=k, diff=float((a.mean() - c.mean()) * sc), p=welch(a, c),
                              g=hedges_g(a, c)))
    ph = holm([t["p"] for t in tests])
    for t, q in zip(tests, ph):
        t["p_holm"] = float(q)
    return tests


summary["familyA"] = family("ricor_reach", BASE)
summary["familyB"] = family("ricor_reach", ["ricor"])
for name in ["familyA", "familyB"]:
    print(f"\n{name}:")
    for t in summary[name]:
        star = "*" if t["p_holm"] < 0.05 else " "
        print(f"  {t['b']:11s} {t['group']:5s} {t['metric']:4s} diff {t['diff']:+7.2f} p_holm {t['p_holm']:.3f}{star} g {t['g']:+.2f}")
json.dump(summary, open(sys.argv[2], "w"), indent=1)

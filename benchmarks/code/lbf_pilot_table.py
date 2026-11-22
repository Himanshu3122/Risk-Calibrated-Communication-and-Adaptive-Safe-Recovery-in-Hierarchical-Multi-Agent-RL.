"""Table and summary of the Level-Based Foraging pilot (generated from the run files).

Usage: python lbf_pilot_table.py ../runs_lbf_pilot ../../../results/lbf_pilot
Writes tab_lbf_pilot.tex, lbf_numbers.tex (macros) and lbf_pilot_summary.json.
"""

import glob
import json
import os
import sys

import numpy as np

from aggregate import converged

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
METHODS = [("comm_mappo", "Comm-MAPPO"), ("admac", "ADMAC-F"), ("hpsf", "HPSF"), ("ricor", r"\method{}"),
           ("no_comm", "No-Comm (bound)")]
GROUPS = {"clean": ["clean"], "iso": ["F1", "F2", "F3", "F4", "F5", "F6"], "comp": ["C1", "C2", "C3"],
          "held": ["U1", "U2", "U3", "U4"], "U3": ["U3"]}
summ = {}
for m, _ in METHODS:
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(src, f"lbf_{m}_s*.json")))]
    assert len(rs) == 3, (m, len(rs))
    d = {}
    for g, cs in GROUPS.items():
        v = [100 * np.mean([r["test"][c]["succ"] for c in cs]) for r in rs]
        d[g] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), seeds=v)
    d["conv"] = int(sum(converged(r["val"], "succ")[0] for r in rs))
    d["FAR"] = float(100 * np.mean([r["rel"]["FAR"] for r in rs]))
    d["FRR"] = float(100 * np.mean([r["rel"]["FRR"] for r in rs]))
    d["train_h"] = float(np.mean([r["train_s"] for r in rs]) / 3600)
    summ[m] = d
json.dump(summ, open(os.path.join(out, "lbf_pilot_summary.json"), "w"), indent=1)

best = {g: max(summ[m][g]["mean"] for m, _ in METHODS) for g in GROUPS}
rows = []
for m, name in METHODS:
    d = summ[m]
    cells = []
    for g in ["clean", "iso", "comp", "held", "U3"]:
        cells.append(f"{d[g]['mean']:.1f}$\\pm${d[g]['sd']:.1f}")
    gate = "--" if m in ("comm_mappo", "hpsf", "no_comm") else f"{d['FAR']:.1f}/{d['FRR']:.1f}"
    rows.append(f"{name} & {d['conv']}/3 & " + " & ".join(cells) + f" & {gate} \\\\")
    if m == "hpsf":
        rows.append("\\midrule")
open(os.path.join(out, "tab_lbf_pilot.tex"), "w").write("\n".join(rows) + "\n")

r1 = summ["comm_mappo"]["clean"]["mean"] - summ["no_comm"]["clean"]["mean"]
bb = max(summ[b]["comp"]["mean"] for b in ["hpsf", "admac", "comm_mappo"])
r2 = summ["ricor"]["comp"]["mean"] - bb
mac = {"LbfRuleOne": f"{r1:.1f}", "LbfRuleTwo": f"{r2:.1f}"}
for m, key in [("ricor", "Ricor"), ("hpsf", "Hpsf"), ("admac", "Admac"), ("comm_mappo", "Comm"), ("no_comm", "Nocomm")]:
    for g, gk in [("clean", "Clean"), ("comp", "Comp"), ("held", "Held"), ("U3", "Uthree")]:
        mac[f"Lbf{key}{gk}"] = f"{summ[m][g]['mean']:.1f}"
mac["LbfRicorFAR"] = f"{summ['ricor']['FAR']:.1f}"
mac["LbfRicorFRR"] = f"{summ['ricor']['FRR']:.1f}"
open(os.path.join(out, "lbf_numbers.tex"), "w").write(
    "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
print(open(os.path.join(out, "tab_lbf_pilot.tex")).read())
print(mac)

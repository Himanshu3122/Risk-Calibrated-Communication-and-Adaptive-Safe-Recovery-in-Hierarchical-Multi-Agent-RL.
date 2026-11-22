"""Aggregate benchmark runs into LaTeX tables, pgfplots data files, and number macros.

Usage: python aggregate.py ../runs ../../../results/bench [MACRO_PREFIX]
(MACRO_PREFIX replaces the leading "B" of every macro name, for follow-up studies.)
Statistical unit = seed. Mean over seeds, 95% percentile bootstrap over seeds (10,000
resamples), Welch t-test of RiCoR vs each other method with Hedges' g, Holm-Bonferroni
within each table family. Convergence: OLS slope of the validation success (TJ) or
capture share (PP) over the final 25% of training; a run counts as converged if the
projected change over that window is below 0.02 in absolute value or the 95% CI of the
slope contains zero.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

GROUPS = {
    "clean": ["clean"],
    "iso": ["F1", "F2", "F3", "F4", "F5", "F6"],
    "comp": ["C1", "C2", "C3"],
    "held": ["U1", "U2", "U3", "U4"],
}
MAIN = ["comm_mappo", "comm_drop", "admac", "beta_rep", "hpsf", "ricor", "oracle", "no_comm"]
BASELINES = ["comm_mappo", "comm_drop", "admac", "beta_rep", "hpsf"]
ABL = {"tj": ["ricor", "ricor_no_split", "ricor_no_unc", "ricor_kappa0", "ricor_fixed", "ricor_no_shield"],
       "pp": ["ricor", "ricor_no_split", "ricor_no_unc", "ricor_fixed"]}
NAMES = {
    "comm_mappo": "Comm-MAPPO", "comm_drop": "Comm-MAPPO+Drop", "admac": "ADMAC-F", "beta_rep": "Beta-Rep",
    "hpsf": "HPSF", "ricor": r"\method{}", "oracle": "Oracle gate (bound)", "no_comm": "No-Comm (bound)",
    "ricor_no_split": "w/o channel/content split", "ricor_no_unc": "w/o uncertainty (point est.)",
    "ricor_kappa0": r"w/o risk conditioning ($\kappa=0$)", "ricor_fixed": "w/o learned modes (fixed rule)",
    "ricor_no_shield": "w/o safety shield",
}
RNG = np.random.default_rng(12345)


def boot(x, n=10000):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def hedges_g(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return 0.0
    d = (a.mean() - b.mean()) / sp
    return float(d * (1 - 3 / (4 * (na + nb) - 9)))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a.var(), 0) and np.allclose(b.var(), 0):
        return 1.0 if np.isclose(a.mean(), b.mean()) else 0.0
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def converged(val, key):
    its = np.array([v["steps"] for v in val], float)
    y = np.array([v[key] for v in val], float)
    k = max(4, int(round(0.25 * len(y))))
    xs, ys = its[-k:], y[-k:]
    res = stats.linregress(xs, ys)
    tcrit = stats.t.ppf(0.975, len(xs) - 2)
    lo, hi = res.slope - tcrit * res.stderr, res.slope + tcrit * res.stderr
    change = res.slope * (xs[-1] - xs[0])
    return bool(abs(change) < 0.02 or (lo <= 0 <= hi)), float(change)


def load(rundir):
    runs = defaultdict(dict)
    for fn in glob.glob(os.path.join(rundir, "*.json")):
        r = json.load(open(fn))
        if "test" not in r:
            continue
        runs[(r["env"], r["method"])][r["seed"]] = r
    return runs


def gm(r, group, key):
    return float(np.mean([r["test"][c][key] for c in GROUPS[group]]))


def fmt(v, nd):
    return f"{v:.{nd}f}"


def ci_cell(vals, nd, scale=1.0):
    v = np.asarray(vals) * scale
    lo, hi = boot(v)
    return rf"\ci{{{fmt(v.mean(), nd)}}}{{{fmt(lo, nd)}}}{{{fmt(hi, nd)}}}"


def main():
    rundir, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    runs = load(rundir)
    macros = {}
    summary = {}
    envs = sorted({e for e, _ in runs})

    def mac(name, val):
        macros[name] = val

    for env in envs:
        E = "TJ" if env == "tj" else "PP"
        prim = "succ"
        prim_scale = 100.0
        seeds_of = {m: sorted(runs[(env, m)]) for m in set(m for e, m in runs if e == env)}
        nseeds = min(len(v) for v in seeds_of.values())
        mac(f"B{E}Seeds", str(nseeds))
        any_r = next(iter(runs[(env, "ricor")].values()))
        mac(f"B{E}Steps", f"{any_r['env_steps']:,}".replace(",", "{,}"))
        mac(f"B{E}Iters", str(any_r["iters"]))
        mac(f"B{E}Episodes", str(any_r["test"]["clean"]["n_ep"]))
        # ---------------- main table
        cols = [("clean", prim), ("iso", prim), ("comp", prim), ("held", prim)]
        if env == "tj":
            cols += [("comp", "cost"), ("comp", "cvar"), ("held", "cost"), ("held", "cvar")]
        else:
            cols += [("comp", "ret"), ("held", "ret")]
        lines = []
        vals = {}
        for m in MAIN:
            if (env, m) not in runs:
                continue
            row = [NAMES[m]]
            for g, k in cols:
                v = [gm(runs[(env, m)][s], g, k) for s in sorted(runs[(env, m)])]
                vals[(m, g, k)] = v
                sc = prim_scale if k == "succ" else 1.0
                nd = 1 if k == "succ" else (2 if env == "tj" else 2)
                row.append(ci_cell(v, nd, sc))
                mac(f"B{E}{m.replace('_', '')}{g}{k}".replace("0", "zero"), fmt(np.mean(v) * sc, nd))
            lines.append(" & ".join(row) + r" \\")
            if m == "hpsf":
                lines.append(r"\midrule")
        open(os.path.join(out, f"tab_main_{env}.tex"), "w").write("\n".join(lines) + "\n")
        # ---------------- tests: RiCoR vs baselines (family per benchmark)
        tests = []
        for b in BASELINES:
            for g, k in cols:
                a_, b_ = vals[("ricor", g, k)], vals[(b, g, k)]
                tests.append((b, g, k, np.mean(a_) - np.mean(b_), welch(a_, b_), hedges_g(a_, b_)))
        adj = holm([t[4] for t in tests])
        tl = []
        nsig = 0
        sig_list = []
        for (b, g, k, diff, p, gg), pa in zip(tests, adj):
            sc = prim_scale if k == "succ" else 1.0
            star = r"$^{*}$" if pa < 0.05 else ""
            if pa < 0.05:
                nsig += 1
                sig_list.append((b, g, k, diff * sc, pa, gg))
            tl.append(f"{b} & {g} & {k} & {diff * sc:+.2f} & {p:.4f} & {pa:.4f}{star} & {gg:+.2f}" + r" \\")
        mac(f"B{E}NTests", str(len(tests)))
        mac(f"B{E}NSig", str(nsig))
        summary[f"{env}_tests"] = [dict(b=t[0], group=t[1], metric=t[2], diff=t[3], p=t[4], p_holm=float(a), g=t[5])
                                   for t, a in zip(tests, adj)]
        open(os.path.join(out, f"tests_{env}.tex"), "w").write("\n".join(tl) + "\n")
        # compact test table: primary metric per group, RiCoR minus baseline, Holm p, g
        ct = []
        for b in BASELINES:
            row = [NAMES[b]]
            for g, k in cols:
                for (bb, gg_, kk, diff, p, h), pa in zip(tests, adj):
                    if bb == b and gg_ == g and kk == k:
                        sc = prim_scale if k == "succ" else 1.0
                        nd = 1 if k == "succ" else 2
                        star = r"$^{*}$" if pa < 0.05 else ""
                        row.append(rf"\begin{{tabular}}[t]{{@{{}}c@{{}}}}{diff * sc:+.{nd}f}{star}\\[-2pt]{{\tiny $p$={pa:.3f}, $g$={h:+.1f}}}\end{{tabular}}")
            ct.append(" & ".join(row) + r" \\")
        open(os.path.join(out, f"tab_tests_{env}.tex"), "w").write("\n".join(ct) + "\n")
        # ---------------- ablations
        al = []
        atests = []
        acols = [("clean", prim), ("comp", prim), ("held", prim)] + ([("comp", "cost"), ("comp", "cvar")] if env == "tj" else [("comp", "ret")])
        avals = {}
        for m in ABL[env]:
            if (env, m) not in runs:
                continue
            row = [NAMES[m]]
            for g, k in acols:
                v = [gm(runs[(env, m)][s], g, k) for s in sorted(runs[(env, m)])]
                avals[(m, g, k)] = v
                sc = prim_scale if k == "succ" else 1.0
                row.append(ci_cell(v, 1 if k == "succ" else 2, sc))
                mac(f"B{E}Abl{m.replace('_', '')}{g}{k}", fmt(np.mean(v) * sc, 1 if k == "succ" else 2))
            ece = [runs[(env, m)][s]["rel"]["ECE"] for s in sorted(runs[(env, m)])]
            row.append(ci_cell(ece, 3))
            al.append(" & ".join(row) + r" \\")
            if m == "ricor":
                al.append(r"\midrule")
            else:
                for g, k in acols:
                    a_, b_ = avals[("ricor", g, k)], avals[(m, g, k)]
                    atests.append((m, g, k, welch(a_, b_), np.mean(b_) - np.mean(a_), hedges_g(b_, a_)))
        aadj = holm([t[3] for t in atests]) if atests else []
        anum = int(sum(a < 0.05 for a in aadj))
        mac(f"B{E}NAblTests", str(len(atests)))
        mac(f"B{E}NAblSig", str(anum))
        summary[f"{env}_abl_tests"] = [dict(m=t[0], group=t[1], metric=t[2], p=t[3], p_holm=float(a), diff=t[4], g=t[5])
                                       for t, a in zip(atests, aadj)]
        # mark significant ablation cells
        txt = "\n".join(al) + "\n"
        open(os.path.join(out, f"tab_ablation_{env}.tex"), "w").write(txt)
        # ---------------- reliability
        rl = []
        for m in ["admac", "beta_rep", "ricor", "ricor_no_split", "ricor_no_unc", "oracle", "comm_mappo", "hpsf"]:
            if (env, m) not in runs:
                continue
            rs = [runs[(env, m)][s]["rel"] for s in sorted(runs[(env, m)])]
            row = [NAMES[m]]
            for k, nd in [("ECE", 3), ("Brier", 3), ("AUROC", 3), ("FAR", 3), ("FRR", 3)]:
                if k in rs[0]:
                    row.append(ci_cell([r[k] for r in rs], nd))
                    mac(f"B{E}Rel{m.replace('_', '')}{k}", fmt(np.mean([r[k] for r in rs]), nd))
                else:
                    row.append("--")
            rl.append(" & ".join(row) + r" \\")
        open(os.path.join(out, f"tab_rel_{env}.tex"), "w").write("\n".join(rl) + "\n")
        mac(f"B{E}ShareBad", fmt(100 * np.mean([r["rel"]["share_bad"] for r in runs[(env, "ricor")].values()]), 1))
        # ---------------- modes (RiCoR learned vs fixed)
        ml = []
        for m in ["ricor", "ricor_fixed"]:
            if (env, m) not in runs:
                continue
            for g in ["clean", "comp", "held"]:
                occ = np.mean([[np.mean([runs[(env, m)][s]["test"][c]["modes"][i] for c in GROUPS[g]]) for i in range(3)]
                               for s in runs[(env, m)]], 0)
                ml.append(f"{NAMES[m]} & {g} & " + " & ".join(f"{100 * o:.1f}" for o in occ) + r" \\")
                for i, nm in enumerate("NSF"):
                    mac(f"B{E}Mode{m.replace('_', '')}{g}{nm}", f"{100 * occ[i]:.1f}")
            # per-seed: share of steps in normal mode under clean
            ps = [runs[(env, m)][s]["test"]["clean"]["modes"][0] for s in sorted(runs[(env, m)])]
            mac(f"B{E}Mode{m.replace('_', '')}SeedsLowN", str(int(sum(p < 0.5 for p in ps))))
        open(os.path.join(out, f"tab_modes_{env}.tex"), "w").write("\n".join(ml) + "\n")
        # ---------------- convergence
        cl = []
        allconv = 0
        alln = 0
        for m in MAIN + [x for x in ABL[env] if x != "ricor"]:
            if (env, m) not in runs:
                continue
            res = [converged(runs[(env, m)][s]["val"], "succ") for s in sorted(runs[(env, m)])]
            nc = sum(r[0] for r in res)
            allconv += nc
            alln += len(res)
            ch = [abs(r[1]) * 100 for r in res]
            lam = [runs[(env, m)][s]["log"][-1]["lam"] for s in sorted(runs[(env, m)])]
            k = max(1, len(runs[(env, m)][min(runs[(env, m)])]["log"]) // 4)
            dlam = [abs(runs[(env, m)][s]["log"][-1]["lam"] - runs[(env, m)][s]["log"][-k]["lam"]) for s in sorted(runs[(env, m)])]
            tcv = [np.mean([x["cvar"] for x in runs[(env, m)][s]["log"][-k:]]) for s in sorted(runs[(env, m)])]
            row = f"{NAMES[m]} & {nc}/{len(res)} & {np.mean(ch):.2f} & {np.max(ch):.2f}"
            if env == "tj":
                row += f" & {np.mean(lam):.2f} & {np.max(dlam):.2f} & {np.mean(tcv):.2f}"
            cl.append(row + r" \\")
        mac(f"B{E}NConv", str(allconv))
        mac(f"B{E}NRuns", str(alln))
        open(os.path.join(out, f"tab_conv_{env}.tex"), "w").write("\n".join(cl) + "\n")
        # ---------------- learning curves (validation, mean and sd over seeds)
        for m in MAIN:
            if (env, m) not in runs:
                continue
            rs = [runs[(env, m)][s] for s in sorted(runs[(env, m)])]
            L = min(len(r["val"]) for r in rs)
            st = np.array([rs[0]["val"][i]["steps"] for i in range(L)])
            Y = np.array([[r["val"][i]["succ"] for i in range(L)] for r in rs]) * 100
            with open(os.path.join(out, f"curve_{env}_{m}.dat"), "w") as f:
                f.write("steps mean lo hi\n")
                for i in range(L):
                    mu, sd = Y[:, i].mean(), Y[:, i].std(ddof=1)
                    f.write(f"{st[i] / 1e6:.4f} {mu:.3f} {mu - sd:.3f} {mu + sd:.3f}\n")
            if env == "tj":
                Lg = np.array([[x["lam"] for x in r["log"]] for r in rs])
                with open(os.path.join(out, f"lam_{env}_{m}.dat"), "w") as f:
                    f.write("steps lam\n")
                    step = max(1, Lg.shape[1] // 60)
                    for i in range(0, Lg.shape[1], step):
                        f.write(f"{(i + 1) * rs[0]['B'] * rs[0]['T'] / 1e6:.4f} {Lg[:, i].mean():.3f}\n")
        # ---------------- loss sweep
        for m in MAIN:
            if (env, m) not in runs:
                continue
            rs = [runs[(env, m)][s] for s in sorted(runs[(env, m)])]
            with open(os.path.join(out, f"sweep_{env}_{m}.dat"), "w") as f:
                f.write("p succ lo hi\n")
                for p in sorted(rs[0]["sweep"]):
                    v = np.array([r["sweep"][p]["succ"] for r in rs]) * 100
                    lo, hi = boot(v)
                    f.write(f"{p} {v.mean():.3f} {lo:.3f} {hi:.3f}\n")
        # ---------------- per-condition primary metric
        pc = []
        for m in MAIN:
            if (env, m) not in runs:
                continue
            row = [NAMES[m]]
            for c in ["clean"] + sum((GROUPS[g] for g in ["iso", "comp", "held"]), []):
                v = np.mean([runs[(env, m)][s]["test"][c]["succ"] for s in runs[(env, m)]]) * 100
                row.append(f"{v:.1f}")
            pc.append(" & ".join(row) + r" \\")
        open(os.path.join(out, f"tab_percond_{env}.tex"), "w").write("\n".join(pc) + "\n")
        # ---------------- runtime
        rt = []
        for m in MAIN:
            if (env, m) not in runs:
                continue
            rs = [runs[(env, m)][s] for s in sorted(runs[(env, m)])]
            lat = [r["test"]["C1"]["lat_ms"] / 1.0 for r in rs]
            tr = [r["train_s"] / 60 for r in rs]
            rt.append(f"{NAMES[m]} & {ci_cell(lat, 2)} & {ci_cell(tr, 1)}" + r" \\")
        open(os.path.join(out, f"tab_runtime_{env}.tex"), "w").write("\n".join(rt) + "\n")
        summary[f"{env}_means"] = {f"{m}|{g}|{k}": float(np.mean(v)) for (m, g, k), v in vals.items()}
        summary[f"{env}_abl_means"] = {f"{m}|{g}|{k}": float(np.mean(v)) for (m, g, k), v in avals.items()}
        summary[f"{env}_sig"] = sig_list
    with open(os.path.join(out, "bench_numbers.tex"), "w") as f:
        f.write("% generated by revision_experiments/ED-01/bench/aggregate.py -- do not edit\n")
        for k, v in sorted(macros.items()):
            k2 = "".join(ch for ch in k if ch.isalpha())
            if len(sys.argv) > 3:
                k2 = sys.argv[3] + k2[1:]
            f.write(f"\\newcommand{{\\{k2}}}{{{v}}}\n")
    json.dump(summary, open(os.path.join(out, "bench_summary.json"), "w"), indent=1, default=float)
    print("wrote", out, len(macros), "macros")


if __name__ == "__main__":
    main()

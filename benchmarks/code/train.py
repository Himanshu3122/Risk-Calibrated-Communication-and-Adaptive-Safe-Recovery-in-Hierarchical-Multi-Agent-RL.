"""Train and evaluate one (benchmark, method, seed) run; write a JSON result file.

Usage: python train.py --env tj --method ricor --seed 0 --iters 600 --out ../runs
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

torch.set_num_threads(1)

from channel import EVAL_CONDITIONS, curriculum_spec, make_spec  # noqa: E402
from core import HP, METHODS, Runner  # noqa: E402

VAL_CONDS = ["clean", "C1", "C2", "C3"]


def ece_score(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def auroc(p, y):
    y = y.astype(bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ps = p[order]
    # average ranks for ties
    i = 0
    r = np.arange(1, len(p) + 1, dtype=float)
    while i < len(p):
        j = i
        while j + 1 < len(p) and ps[j + 1] == ps[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    ranks[order] = r
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def cvar(x, alpha=0.9):
    s = np.sort(x)[::-1]
    k = max(1, int(np.ceil((1 - alpha) * len(s))))
    return float(s[:k].mean())


def evaluate(run, cond, n_ep, seed_base, loss=None, batch=250):
    env = run.env
    out = dict(ret=[], cost=[], succ=[], modes=np.zeros(3), lat=0.0, steps=0, shield=0)
    rel = dict(rho=[], acc=[], wv=[])
    for b in range(int(np.ceil(n_ep / batch))):
        nb = min(batch, n_ep - b * batch)
        spec_rng = np.random.default_rng([seed_base, b, 0])
        spec = make_spec(nb, env.N, run.env_name, cond, spec_rng, loss=loss)
        _, st = run.rollout(spec, np.random.default_rng([seed_base, b, 1]), np.random.default_rng([seed_base, b, 2]),
                            train=False, greedy=True)
        out["ret"].append(st["ep_rew"])
        out["cost"].append(st["ep_cost"])
        out["succ"].append(st["success"] if "success" in st else st["capture"])
        out["modes"] += st["modes"]
        out["lat"] += st["lat"]
        out["steps"] += env.T
        out["shield"] += st["shield"]
        if st["rho"]:
            rel["rho"].append(np.concatenate(st["rho"]))
        rel["acc"].append(np.concatenate(st["acc"]))
        rel["wv"].append(np.concatenate(st["wv"]))
    ret, cost, succ = (np.concatenate(out[k]) for k in ("ret", "cost", "succ"))
    res = dict(
        ret=float(ret.mean()), cost=float(cost.mean()), cvar=cvar(cost), succ=float(succ.mean()),
        modes=(out["modes"] / max(out["modes"].sum(), 1)).tolist(), lat_ms=1000 * out["lat"] / out["steps"] / 1,
        shield_per_ep=out["shield"] / n_ep, n_ep=n_ep,
    )
    return res, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--val_every", type=int, default=10)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--n_val", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no_eval", action="store_true")
    ap.add_argument("--budget", type=float, default=None, help="override the CVaR cost budget d (default: HP)")
    a = ap.parse_args()
    if a.budget is not None:
        HP["budget"] = a.budget
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, f"{a.env}_{a.method}_s{a.seed}.json")
    run = Runner(a.env, a.method, a.seed)
    cfg = run.cfg
    rng_env = np.random.default_rng([a.seed, 1])
    rng_ch = np.random.default_rng([a.seed, 2])
    rng_cur = np.random.default_rng([a.seed, 3])
    B = HP["B"]
    log = []
    val = []
    t0 = time.time()
    for it in range(a.iters):
        frac = it / a.iters
        spec = curriculum_spec(B, run.env.N, a.env, frac, rng_cur, clean_only=not cfg["curriculum"])
        traj, st = run.rollout(spec, rng_env, rng_ch, train=True, greedy=False, train_noise=True)
        run.update(traj, st, frac)
        log.append(dict(it=it, ret=float(st["ep_rew"].mean()), cost=float(st["ep_cost"].mean()),
                        cvar=cvar(st["ep_cost"]), lam=run.lam,
                        succ=float((st["success"] if "success" in st else st["capture"]).mean())))
        if (it + 1) % a.val_every == 0 or it == 0:
            vr = {}
            for ci, c in enumerate(VAL_CONDS):
                r, _ = evaluate(run, c, a.n_val, 900 + ci, batch=a.n_val)
                vr[c] = dict(ret=r["ret"], cost=r["cost"], succ=r["succ"])
            val.append(dict(it=it + 1, steps=(it + 1) * B * run.env.T, lam=run.lam,
                            ret=float(np.mean([vr[c]["ret"] for c in VAL_CONDS])),
                            cost=float(np.mean([vr[c]["cost"] for c in VAL_CONDS])),
                            succ=float(np.mean([vr[c]["succ"] for c in VAL_CONDS])), per=vr))
            print(f"it {it + 1} t {time.time() - t0:.0f}s val_succ {val[-1]['succ']:.3f} val_ret {val[-1]['ret']:.2f} "
                  f"lam {run.lam:.2f}", flush=True)
    train_s = time.time() - t0
    result = dict(env=a.env, method=a.method, seed=a.seed, iters=a.iters, B=B, T=run.env.T,
                  env_steps=a.iters * B * run.env.T, train_s=train_s, log=log, val=val, hp=HP, cfg=cfg,
                  n_params=int(sum(p.numel() for p in run.nets.parameters())))
    if not a.no_eval:
        # temperature calibration on validation episodes under compound faults
        sr = []
        for k, c in enumerate(["C1", "C2", "C3"]):
            spec = make_spec(64, run.env.N, a.env, c, np.random.default_rng([a.seed, 777, k]))
            sr.append((spec, np.random.default_rng([a.seed, 778, k]), np.random.default_rng([a.seed, 779, k])))
        run.calibrate(sr)
        result["temps"] = [run.T_ch, run.T_cr]
        test = {}
        pool = dict(rho=[], acc=[], wv=[])
        for ci, c in enumerate(EVAL_CONDITIONS):
            r, rel = evaluate(run, c, a.n_test, 20000 + ci)
            test[c] = r
            for k in pool:
                if rel[k]:
                    pool[k].append(np.concatenate(rel[k]))
        sweep = {}
        for li, p in enumerate([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]):
            r, _ = evaluate(run, "L", a.n_test // 2, 30000 + li, loss=p)
            sweep[f"{p:.1f}"] = r
        acc = np.concatenate(pool["acc"]).astype(bool)
        wv = np.concatenate(pool["wv"]).astype(bool)
        relm = dict(FAR=float(wv[~acc].mean()), FRR=float((~wv[acc]).mean()), share_bad=float((~acc).mean()))
        if pool["rho"]:
            rho = np.concatenate(pool["rho"]).astype(float)
            rng = np.random.default_rng(0)
            sub = rng.choice(len(rho), size=min(len(rho), 300000), replace=False)
            relm.update(ECE=ece_score(rho, acc), Brier=float(((rho - acc) ** 2).mean()),
                        AUROC=auroc(rho[sub], acc[sub]))
        result.update(test=test, sweep=sweep, rel=relm, total_s=time.time() - t0)
    with open(fn, "w") as f:
        json.dump(result, f)
    print(f"done {fn} train {train_s:.0f}s total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

"""Diagnostic: train one configuration briefly and print training/eval statistics
(mode occupancy, acceptance, shield triggers, reliability AUROC) every k iterations."""
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)
from channel import curriculum_spec, make_spec  # noqa: E402
from core import Runner  # noqa: E402

env, method, iters, every = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
r = Runner(env, method, 7)
rng, rc, rcur = np.random.default_rng(1), np.random.default_rng(2), np.random.default_rng(3)
t0 = time.time()
for it in range(iters):
    frac = it / iters
    spec = curriculum_spec(32, r.env.N, env, frac, rcur, clean_only=not r.cfg["curriculum"])
    tr, st = r.rollout(spec, rng, rc, train=True, train_noise=True)
    r.update(tr, st, frac)
    if (it + 1) % every == 0:
        out = []
        for c in ["clean", "F1", "C2"]:
            _, s = r.rollout(make_spec(64, r.env.N, env, c, np.random.default_rng(5)), np.random.default_rng(6),
                             np.random.default_rng(7), train=False, greedy=True)
            acc = np.concatenate(s["acc"])
            wv = np.concatenate(s["wv"])
            succ = s.get("success", s.get("capture"))
            m = s["modes"] / max(1, s["modes"].sum())
            out.append(f"{c}: succ {succ.mean():.2f} ret {s['ep_rew'].mean():.1f} FAR {wv[~acc].mean() if (~acc).any() else 0:.2f} "
                       f"FRR {(~wv[acc]).mean():.2f} modes {np.round(m, 2)} shield/ep {s['shield'] / 64:.1f}")
        print(f"it {it + 1} {time.time() - t0:.0f}s lam {r.lam:.1f} train_succ {st.get('success', st.get('capture')).mean():.2f} | "
              + " | ".join(out), flush=True)

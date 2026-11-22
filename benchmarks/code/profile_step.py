"""Timing probe: one training rollout and one update per method (used to size the budget)."""
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)
from channel import curriculum_spec  # noqa: E402
from core import Runner  # noqa: E402

envs = sys.argv[1].split(",")
methods = sys.argv[2].split(",")
for e in envs:
    for m in methods:
        r = Runner(e, m, 0)
        rng = np.random.default_rng(0)
        spec = curriculum_spec(32, r.env.N, e, 0.7, rng)
        t = time.time()
        tr, st = r.rollout(spec, rng, np.random.default_rng(1), train=True, train_noise=True)
        t1 = time.time()
        r.update(tr, st, 0.7)
        t2 = time.time()
        print(e, m, "rollout %.2f update %.2f" % (t1 - t, t2 - t1), flush=True)

"""Throughput probe: k training iterations of one configuration; prints seconds per iteration."""
import sys
import time

import numpy as np
import torch

torch.set_num_threads(1)
from channel import curriculum_spec  # noqa: E402
from core import Runner  # noqa: E402

env, method, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
r = Runner(env, method, 0)
rng, rc, rcur = np.random.default_rng(1), np.random.default_rng(2), np.random.default_rng(3)
spec = curriculum_spec(32, r.env.N, env, 0.7, rcur)
tr, st = r.rollout(spec, rng, rc, train=True)  # warm-up
t = time.time()
for _ in range(k):
    tr, st = r.rollout(spec, rng, rc, train=True, train_noise=True)
    r.update(tr, st, 0.7)
print(f"{env} {method} {(time.time() - t) / k:.2f} s/iter", flush=True)

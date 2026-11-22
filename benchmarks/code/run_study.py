"""Run the complete benchmark programme: every (benchmark, configuration, seed) with a
fixed number of parallel single-threaded workers. Existing result files are skipped,
so the script can be restarted.

Usage: python run_study.py --workers 12 --seeds 10 --tj_iters N --pp_iters M --out ../runs
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TJ = ["ricor", "hpsf", "admac", "beta_rep", "comm_mappo", "comm_drop", "oracle", "no_comm",
      "ricor_no_split", "ricor_no_unc", "ricor_kappa0", "ricor_fixed", "ricor_no_shield"]
PP = ["ricor", "hpsf", "admac", "beta_rep", "comm_mappo", "comm_drop", "oracle", "no_comm",
      "ricor_no_split", "ricor_no_unc", "ricor_fixed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tj_iters", type=int, required=True)
    ap.add_argument("--pp_iters", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", default="pp,tj")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for env in a.envs.split(","):
        ms, it = (TJ, a.tj_iters) if env == "tj" else (PP, a.pp_iters)
        for s in range(a.seeds):
            for m in ms:
                fn = os.path.join(a.out, f"{env}_{m}_s{s}.json")
                if not os.path.exists(fn):
                    jobs.append((env, m, s, it))

    def run(job):
        env, m, s, it = job
        log = os.path.join(a.out, f"{env}_{m}_s{s}.log")
        t = time.time()
        envv = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with open(log, "w") as f:
            rc = subprocess.call([sys.executable, os.path.join(HERE, "train.py"), "--env", env, "--method", m,
                                  "--seed", str(s), "--iters", str(it), "--out", a.out], stdout=f, stderr=subprocess.STDOUT,
                                 cwd=HERE, env=envv)
        print(f"{time.strftime('%H:%M:%S')} {env} {m} s{s} rc={rc} {time.time() - t:.0f}s", flush=True)

    print(f"{len(jobs)} jobs", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, jobs))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

"""Traffic Junction follow-up 3: reachability shield (see ../TJ_REACH_SHIELD_PLAN.md).

9 configurations x seeds 10-19, 500 iterations, cost budget d = 2, 1,000 test episodes per
condition. Existing result files are skipped, so the script can be restarted.

Usage: python run_reach.py --workers 13 --out_root ..
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ["ricor_reach", "ricor", "oracle_reach", "hpsf", "admac", "beta_rep", "comm_mappo", "comm_drop", "no_comm"]
COST = dict(ricor_reach=1.9, ricor=1.8, oracle_reach=1.1, hpsf=1.7, admac=1.4, beta_rep=1.05, comm_mappo=1.05,
            comm_drop=1.05, no_comm=1.05)
SEEDS = range(10, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--out_root", required=True)
    a = ap.parse_args()
    out = os.path.join(a.out_root, "runs_tj_reach")
    os.makedirs(out, exist_ok=True)
    jobs = [(COST[m], m, s) for s in SEEDS for m in METHODS
            if not os.path.exists(os.path.join(out, f"tj_{m}_s{s}.json"))]
    jobs.sort(key=lambda j: -j[0])

    def run(job):
        _, m, s = job
        cmd = [sys.executable, os.path.join(HERE, "train.py"), "--env", "tj", "--method", m, "--seed", str(s),
               "--iters", "500", "--out", out]
        t = time.time()
        envv = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with open(os.path.join(out, f"tj_{m}_s{s}.log"), "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=envv)
        print(f"{time.strftime('%H:%M:%S')} {m} s{s} rc={rc} {time.time() - t:.0f}s", flush=True)

    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} tj_reach: {len(jobs)} jobs", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, jobs))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

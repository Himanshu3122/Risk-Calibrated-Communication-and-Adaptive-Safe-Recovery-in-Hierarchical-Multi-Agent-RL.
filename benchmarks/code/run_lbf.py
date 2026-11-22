"""Level-Based Foraging study (see ../LBF_PILOT_PLAN.md for the plan and decision rule).

  lbf_pilot : 5 methods x seeds, 1,250 iterations (2M steps), 500 test episodes
  lbf_full  : 5 methods x seeds, 12,500 iterations (20M steps), 1,000 test episodes

Existing result files are skipped, so the script can be restarted.

Usage: python run_lbf.py --study lbf_pilot --seeds 3 --workers 14 --out_root ..
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ["ricor", "hpsf", "admac", "comm_mappo", "no_comm"]
COST = dict(ricor=1.5, hpsf=1.45, admac=1.25, comm_mappo=1.0, no_comm=1.0)  # measured steps/s ratios
STUDIES = {
    "lbf_pilot": dict(iters=1250, val_every=25, n_test=500),
    "lbf_full": dict(iters=12500, val_every=50, n_test=1000),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, choices=list(STUDIES))
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--out_root", required=True)
    a = ap.parse_args()
    st = STUDIES[a.study]
    out = os.path.join(a.out_root, "runs_" + a.study)
    os.makedirs(out, exist_ok=True)
    jobs = [(COST[m], m, s) for s in range(a.seeds) for m in METHODS
            if not os.path.exists(os.path.join(out, f"lbf_{m}_s{s}.json"))]
    jobs.sort(key=lambda j: -j[0])

    def run(job):
        _, m, s = job
        cmd = [sys.executable, os.path.join(HERE, "train.py"), "--env", "lbf", "--method", m, "--seed", str(s),
               "--iters", str(st["iters"]), "--val_every", str(st["val_every"]), "--n_test", str(st["n_test"]),
               "--out", out]
        t = time.time()
        envv = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with open(os.path.join(out, f"lbf_{m}_s{s}.log"), "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=envv)
        print(f"{time.strftime('%H:%M:%S')} {a.study} {m} s{s} rc={rc} {time.time() - t:.0f}s", flush=True)

    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {a.study}: {len(jobs)} jobs", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, jobs))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

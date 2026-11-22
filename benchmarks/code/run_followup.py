"""Follow-up studies requested in the pre-resubmission assessment (2026-11-19).

  pp_long : Predator-Prey, the six methods and two bounds, 1200 iterations (3x the main
            study), so that the baselines can reach the convergence criterion.
  tj_d6   : Traffic Junction, the six methods and two bounds, unchanged 500 iterations,
            cost budget d = 6 instead of d = 2. d = 6 is the smallest integer above the
            training CVaR_0.9 of the No-Comm bound in the main study (5.28), i.e. a budget
            that a policy without messages already meets. Chosen after the main study and
            reported as a separate, post-hoc experiment.

Seeds, test episodes and every other setting are those of the main study. Existing result
files are skipped, so the script can be restarted.

Usage: python run_followup.py --workers 12 --out_root ..
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = ["ricor", "hpsf", "admac", "beta_rep", "comm_mappo", "comm_drop", "oracle", "no_comm"]
# expected cost (s, from the main study's training times) for longest-first scheduling
COST = dict(ricor=1.8, hpsf=1.7, admac=1.4, beta_rep=1.05, comm_mappo=1.05, comm_drop=1.05, oracle=1.05,
            no_comm=1.05)
STUDIES = {
    "pp_long": dict(env="pp", iters=1200, budget=None, scale=3.0),
    "tj_d6": dict(env="tj", iters=500, budget=6.0, scale=0.6),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--studies", default="pp_long,tj_d6")
    a = ap.parse_args()
    jobs = []
    for name in a.studies.split(","):
        st = STUDIES[name]
        out = os.path.join(a.out_root, "runs_" + name)
        os.makedirs(out, exist_ok=True)
        for s in range(a.seeds):
            for m in MAIN:
                if not os.path.exists(os.path.join(out, f"{st['env']}_{m}_s{s}.json")):
                    jobs.append((COST[m] * st["scale"], name, st, m, s, out))
    jobs.sort(key=lambda j: -j[0])  # longest first

    def run(job):
        _, name, st, m, s, out = job
        log = os.path.join(out, f"{st['env']}_{m}_s{s}.log")
        cmd = [sys.executable, os.path.join(HERE, "train.py"), "--env", st["env"], "--method", m, "--seed", str(s),
               "--iters", str(st["iters"]), "--out", out]
        if st["budget"] is not None:
            cmd += ["--budget", str(st["budget"])]
        t = time.time()
        envv = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with open(log, "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=HERE, env=envv)
        print(f"{time.strftime('%H:%M:%S')} {name} {m} s{s} rc={rc} {time.time() - t:.0f}s", flush=True)

    print(f"{len(jobs)} jobs", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, jobs))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

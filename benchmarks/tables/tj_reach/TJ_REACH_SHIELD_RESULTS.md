# TJ reachability-shield study: results (2026-12-12)

Plan: TJ_REACH_SHIELD_PLAN.md. Runs: runs_tj_reach/ (90/90, all rc=0, finished 02:55).
Tests: results/tj_reach_tests.json (bench/reach_tests.py). Seeds 10-19, d=2, 500 iterations.

## Group means (success %, cost = collisions/episode)

| Config | conv | clean | iso | comp | held | comp cost | held cost |
|---|---|---|---|---|---|---|---|
| ricor_reach | 6/10 | 89.9 | 44.5 | 16.7 | 22.4 | 17.87 | 20.02 |
| ricor | 8/10 | 76.1 | 34.9 | 12.7 | 18.5 | 21.00 | 20.79 |
| oracle_reach | 7/10 | 94.9 | 58.2 | 28.8 | 31.7 | 14.83 | 16.17 |
| hpsf | 6/10 | 89.2 | 37.9 | 20.1 | 31.2 | 9.57 | 9.21 |
| admac / beta_rep / comm_mappo / comm_drop / no_comm | 10/10 | 25.2 | 26.4 | 26.5 | 26.2 | 2.26 | 2.24 |

All four unshielded baselines produced exactly the No-Comm outcomes in every seed, as in the main study.

## Primary question (pre-registered)
Is ricor_reach above every unshielded baseline under compound and held-out faults? **No.**
It is significantly below them: compound -9.8 points (p_holm < 0.001), held-out -3.8 points (p_holm = 0.014),
with about 8-9 times their collision cost. Clean (+64.7) and isolated (+18.1) remain significantly above.
Against HPSF: no significant success difference in any condition; cost significantly higher (+8.3, +10.8).

## Family B (ricor_reach vs ricor)
Significant gains under isolated (+9.6), compound (+3.9) and held-out (+3.9) faults; clean +13.8 (p_holm 0.072);
cost differences not significant.

## Reading
The reachability shield helps RiCoR, but not enough to overturn the negative TJ result. With an oracle gate the
same shield exceeds the baselines (28.8 vs 26.5 compound; 31.7 vs 26.2 held-out), which points at gate quality,
not the shield, as the remaining bottleneck. Oracle results are descriptive only (not in the test families).
Post hoc study; to be reported as such regardless of outcome.

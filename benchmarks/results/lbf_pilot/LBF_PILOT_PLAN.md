# LBF pilot: plan and decision rule (written 2026-11-20, before any pilot result)

## Task
Level-Based Foraging, official task Foraging-2s-10x10-4p-3f-v3 (lbforaging 2.0.0): 10x10 grid,
4 agents, 3 items, sight 2, 50 steps. Vectorized reimplementation in `bench/envs.py`, checked
against the official package by `bench/test_lbf.py`: 0 mismatches in 100,000 transitions and
400,000 agent views, and matching initial-state distributions (all chi-square p > 0.5).

## Methods
RiCoR, HPSF, ADMAC-F, Comm-MAPPO and No-Comm. Comm-MAPPO+Drop, Beta-Rep and the Oracle gate are
left out to save compute. They were never the strongest comparison in the main Predator-Prey
study or in its longer-training follow-up. This choice was made before any LBF result.

## Pilot
3 seeds (0-2), 1,250 iterations = 2M environment steps (10% of the 20M steps that Papoudakis et
al., NeurIPS 2021, used for on-policy methods on LBF). 500 test episodes per condition.
Metric: normalized team return (share of item levels collected).

## Decision rule (fixed before the pilot)
Run the full study only if both hold, using test means over the 3 seeds:
1. Messages matter: Comm-MAPPO minus No-Comm under the clean channel is at least 0.05.
2. RiCoR under compound faults (mean of C1-C3) is at least the best of HPSF, ADMAC-F and Comm-MAPPO.

If either fails, the full study is not run, and the pilot is reported as a pilot.

## Full study (only if the rule passes)
Same five methods, 5 seeds (0-4; fixed 2026-11-20 at the author's request, while the pilot
was running and before any pilot result), 20M steps (12,500 iterations), 1,000 test episodes
per condition. Results are reported whatever they show. Pilot runs are not reused.

# Traffic Junction follow-up 3: a shield that treats unaccepted reports as unknown

Written 2026-12-12, before any run of this experiment. The change is motivated by the main-study
Traffic Junction results (Section 8, "Why Traffic Junction went the other way") and is therefore a
change made after inspecting test results. It is reported as such, separately from the main study,
whatever its outcome.

## Change
The original shield brakes only for cars placed by currently accepted reports, so a car whose
report is lost or rejected is treated as absent. The reachability shield keeps, for each link, the
last accepted report and its age (the age of the held message when it was accepted, plus one per
step since). If the current report of a sender is not accepted and its last accepted report placed
an active car at route index p with age a, the shield treats the cells p, ..., p+a of that car's
route as possibly occupied (a car moves at most one cell per step) and brakes a car whose next cell
is among them. The original rules for accepted reports are kept. It uses only information the
receiving car holds.

## Design
- Benchmark and settings: Traffic Junction exactly as in the main study (500 iterations, d = 2,
  same hyperparameters, fault conditions, test protocol, 1,000 test episodes per condition).
- Fresh seeds 10-19 (the main study used 0-9).
- Configurations (9): RiCoR with the reachability shield (ricor_reach), RiCoR with the original
  shield (ricor), oracle gate with the reachability shield (oracle_reach), HPSF, Comm-MAPPO,
  Comm-MAPPO+Drop, ADMAC-F, Beta-Rep, No-Comm.

## Analysis (fixed before the runs)
- Family A (30 tests, Holm): ricor_reach minus each of the five baselines, success in the four
  condition groups and mean cost under compound and held-out faults. Welch's t-test, Hedges' g.
- Family B (6 tests, Holm): ricor_reach minus ricor, the same six quantities.
- Primary question: does ricor_reach have a higher success rate than every unshielded baseline
  under compound and held-out faults? Secondary: does it improve on ricor?
- All results are reported in the paper whatever they show. No setting is changed after the runs.

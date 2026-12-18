# Fixed simulation budget with 400k risk scoring

Frozen baseline, fixed 20-epoch risk model seed 731. Four repeats, 20 tasks,
8 groups of 16 slots per task and 375 ticks. Each arm costs 3,840,000
transitions. Matched per-slot noise and reset tables, sampling from the
diagnostic bank with replacement. Slot trajectories may diverge. Run
large_split.sh (array 0–159), then large_report.sh. Index 14 used a separate
same-seed rerun due to a slow node. Each index contributes once.

| Quantity | Plain | Split | Paired 95% interval for difference |
|---|---:|---:|---:|
| Completed branches | 88931 | 68136 | |
| Failed branches | 881 | 1115 | |
| Unweighted failure fraction | 0.991% | 1.636% | +0.535 to +0.760 pp |
| Failures / 10k steps | 2.294 | 2.904 | +0.396 to +0.828 |
| Safety / 10k | 2.234 | 2.672 | +0.234 to +0.651 |
| Timeouts / 10k | 0.060 | 0.232 | +0.112 to +0.237 |
| Failed reset events / 10k | 2.294 | 2.703 | +0.206 to +0.617 |
| Weighted first-episode risk | 1.016% | 1.213% | −0.010 to +0.409 pp |

Bootstrap matched groups within tasks. All four repeats increased raw
failure counts (201→294, 232→304, 226→263, 222→254). Counting one failure
per reset event gives 881→1038. Different events can reuse a physical reset.

45,422 splits in 84,032 attempts over 240,000 group ticks (18.93% of ticks,
1.183 events per 100 slot steps). Each event splits one high-risk state
and merges two low-risk states. Threshold .5 and gap .15 use the raw
class-balanced training score (success steps retained at 1%), not calibrated
failure probabilities. Mean within-group ESS fraction was .756.

The window censors later resets before timeout. Completed-branch proportions
measure collection composition. Only first episodes have full horizons.
Weighted first-episode group variance ratio 1.17 gives no evidence of variance
reduction here. This is a sampling diagnostic without PPO updates.

## Reset-bank coverage

The original N16 output and complete aggregate JSON both matched the rerun
byte for byte. Run large_rows.py after large_report.py to reconstruct the
sampled bank row from the seed, birth slot and tick across all repeats.

| Distinct (task, reset row) | Plain | Split | Shared |
|---|---:|---:|---:|
| Completed at least once | 19161 | 17941 | 17559 |
| Failed at least once | 790 | 918 | 278 |
| Safety | 769 | 880 | 258 |
| Timeout | 23 | 47 | 16 |

Failed row count rose 16.2% while overall completed row coverage fell.
The 89 split timeouts came from 49 reset events across 47 rows and 12 tasks,
with at most 7 per row. Thus 40 were additional timeout siblings. A row can
have different outcomes across draws. Row diversity does not identify
distinct failure mechanisms or independent observations.

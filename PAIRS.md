# Independent policy suffixes

Start 1,000 fresh stochastic prefixes per task from the 20-task diagnostic
bank. At each fixed pre-action tick, copy all surviving simulator states,
including history, gripper latch and previous action. Run exactly two
independent policy suffixes to first terminal, including the 375-step timeout.
No merges, filtering, further splits or policy updates. The fixed-20-epoch
400k seed 731 classifier only ranks states for retrospective analysis.
Use pair_job.sh (indices 0–99), pair_report.sh and pair_task.py under env317.
pair_results.json includes a globally pooled decile. Here the high group
takes floor(10% of active states) separately per task (pair_task.json).

| Tick | Active pairs | Discordant | High pairs | High discordant | High both fail | High branch failure |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 20000 | 441 | 2000 | 83 | 3 | 2.23% |
| 10 | 16828 | 298 | 1672 | 61 | 8 | 2.30% |
| 20 | 14788 | 214 | 1471 | 54 | 15 | 2.86% |
| 40 | 10049 | 82 | 995 | 35 | 31 | 4.87% |
| 80 | 3694 | 26 | 363 | 10 | 33 | 10.47% |

Discordance means one success and one failure. Branch failure probability
is (discordant + 2 × both fail) / (2 × pairs). At a fixed state with failure
probability p and independent continuation noise, discordance has probability
2p(1−p). Aggregate by averaging this expression over states. Pooling states with
different risks can produce outcome correlation even with independent noise.

All paired first joint targets differed after clipping. At tick 20, 7.05% of
pairs switched to different gripper latch values and 89.64% ended at different
times. Among 13,507 pairs still live after five more steps, the median TCP
distance was 6.43 mm and 4,012 exceeded 10 mm. Motion differences do not imply
different outcomes. The risk sets and surviving cohorts change over time.
This experiment does not measure net yield at fixed simulation cost.

## Cost of discordance

Run pair_yield.py after pair_task.py. Count both suffixes including their
terminal steps, excluding prefix generation, screening and cloning. These
are retrospective yields for the top decile within each task.

| Tick | Suffix steps | Mixed per 10k | Safety | Timeout | Estimated within-cell variance share |
|---:|---:|---:|---:|---:|---:|
|0|264971|3.13|2.57|0.57|91.0%|
|10|226196|2.70|2.08|0.62|93.2%|
|20|202075|2.67|1.78|0.89|97.9%|
|40|156167|2.24|1.54|0.70|97.7%|
|80|69622|1.44|1.01|0.43|87.8%|

Last column uses all surviving pairs grouped by task and reset family,
excluding cells with fewer than two pairs (2 pairs at tick 40 and 6 at 80).
The double-failure rate estimates E[p²]. Estimate the squared mean via
cross-products of distinct pairs' mean outcomes, both overall and within
cells weighted by survivor counts. Ratios can be noisy with rare double
failures. The share refers to variation of conditional risks across states,
not the fraction of terminal outcome variance one can predict. No claim of
recoverability from observed features or of an optimal split time.

Counting both failed children in double failures, top-decile failures per 10k suffix steps at ticks 0/10/20/40/80 are
3.36 / 3.4 / 4.16 / 6.21 / 10.92. Shared prefixes make these correlated failures.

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

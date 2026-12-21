# Where did the extra failures come from?

**In the long run, splitting added 79,342 training failures. Starts near assembly alone accounted for 36,111 of those.** That was the only one of the seven starting types for which the effective sample size of failure weights increased after grouping branches from a shared reset. The rise was 5.04%, well below the 40.26% increase in actions allocated to those starts.

The [long comparison](LONG.md) finished with 25 more successes than ordinary PPO. The largest net gain by starting type was 17 on random starts, despite a 5.00% drop in their training failure ESS. Starts near assembly gained four successes against ordinary PPO, yet lost 20 against the frozen policy. Within this starting type, RJ45 gained 13 trials against ordinary while the other tasks together lost nine. The task and starting-type breakdowns overlap. Their contributions cannot be added to each other.

### Interpreting these counts

* A training action is one simulator step. A branch keeps the type of its original reset. A failure is a safety failure or a pure timeout. To compute reset ESS, add the normalized per-pass loss coefficients of all failures from a single reset, keeping workers separate. Divide the squared sum of these reset totals by the sum of their squares. The [accounting code](start_groups.py) matches the float32 coefficients used by the learner and the totals in the primary report. Compute ESS separately for each group. These values generally do not sum to the overall ESS.
* Validation counts all 20,480 trials at the 15-second deadline. A gain is a trial that only the method finished cleanly. A loss means only ordinary PPO succeeded. The last three columns show changes in failures, method minus ordinary. Early and later refer to safety terminations by action five and after action five, respectively. Timeouts exclude simultaneous safety failures. The three columns sum to the negative of the net gain.
* We chose these descriptive summaries after examining the long comparison. Each row pools five tasks in the proportions observed in the fixed bank. Small differences may reflect repeated slots or training variation. These tables inform new hypotheses. All [selection and replication decisions](SEARCH.md) use the full five-task comparison.

## 6,000 updates with the original entropy bonus

### Limited safety splitting over the long run

**Training exposure**

| Start | Ordinary actions | Method actions | Ordinary failures | Method failures | Ordinary reset ESS | Method reset ESS | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 508,792,753 | 485,369,613 | 116,800 | 131,287 | 116,800 | 110,964 | −5.00% |
| Assembled | 15,792,200 | 14,731,697 | 4,800 | 4,856 | 4,800 | 4,208 | −12.33% |
| Near assembly | 166,878,553 | 234,065,676 | 90,055 | 126,166 | 90,055 | 94,590 | +5.04% |
| Pick | 103,139,674 | 95,996,842 | 27,928 | 29,028 | 27,928 | 26,947 | −3.51% |
| Grasp near goal | 138,619,542 | 124,840,489 | 39,204 | 39,148 | 39,204 | 37,101 | −5.36% |
| Grasped | 143,770,100 | 130,088,507 | 38,120 | 37,826 | 38,120 | 35,347 | −7.27% |
| Near grasp | 495,871,178 | 487,771,176 | 134,539 | 162,477 | 134,539 | 131,376 | −2.35% |

**Paired validation**

| Start | Trials | 53k failures | Ordinary failures | Method failures | Gained | Lost | Net | Extra early | Extra later | Extra timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 4,762 | 61 | 70 | 53 | 65 | 48 | +17 | 0 | -8 | -9 |
| Assembled | 4,139 | 8 | 8 | 8 | 3 | 3 | 0 | 0 | +1 | -1 |
| Near assembly | 1,995 | 72 | 96 | 92 | 72 | 68 | +4 | +1 | +2 | -7 |
| Pick | 1,139 | 19 | 14 | 13 | 13 | 12 | +1 | 0 | 0 | -1 |
| Grasp near goal | 1,817 | 18 | 14 | 16 | 14 | 16 | -2 | 0 | +1 | +1 |
| Grasped | 1,870 | 13 | 17 | 19 | 16 | 18 | -2 | 0 | 0 | +2 |
| Near grasp | 4,758 | 80 | 92 | 85 | 74 | 67 | +7 | +2 | -8 | -1 |

The [underlying counts](longStarts.json) include all 35 combinations of task and starting type. Regenerate from the archived records and public summaries with the following CPU command.

    ./pyfast "$a/start_groups.py" "$root" long > longStarts.json

### Separating action counts from failure rates

Each cell is one task paired with one starting type. Within a cell, let $B$ count training actions and let $r$ be failures per action. Subscripts 1 and 0 refer to the method and ordinary PPO. The exact identity

$$
B_1 r_1-B_0 r_0=(B_1-B_0)\frac{r_1+r_0}{2}+(r_1-r_0)\frac{B_1+B_0}{2}
$$

separates a change in failure counts into two terms. The first measures changes in the allocation of simulator actions at the average local rate. The second measures changes in rates at the average local action count. We add each term across all 35 cells before rounding. These are descriptions of observed policies. Variation within a cell can still reflect different initial slots, branching schedules, episode lengths and policy changes.

| Failure group | Net count | From changes in action counts | From changes in failure rates |
|---|---:|---:|---:|
| All failures | +79,342 | +20,975 | +58,367 |
| Safety | +56,817 | +19,149 | +37,668 |
| Of which by action 5 | +602 | +4,470 | −3,868 |
| Pure timeout | +22,525 | +1,826 | +20,699 |

The 35-cell rate term accounts for about 74% of the total difference. At a coarser level, the near-assembly category alone had 5.396 failures per 10,000 actions under ordinary PPO and 5.390 with splitting. Its extra failures came almost entirely from greater exposure. The attribution depends on how finely the trajectories are grouped.

Use [start_rates.py](start_rates.py) with the corresponding starting-type JSON to reproduce the decomposition by task, by starting type and by their combinations. The calculation uses only the published counts.

    ./pyfast "$a/start_rates.py" "$a/longStarts.json"

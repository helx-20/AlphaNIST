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

## 1,000 updates without the bonus

### Limited safety splitting

**Training exposure**

| Start | Ordinary actions | Method actions | Ordinary failures | Method failures | Ordinary reset ESS | Method reset ESS | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 85,514,424 | 81,505,712 | 13,025 | 16,325 | 13,025 | 12,038 | −7.57% |
| Assembled | 2,705,945 | 2,625,494 | 846 | 799 | 846 | 704 | −16.80% |
| Near assembly | 28,671,816 | 40,298,608 | 11,510 | 16,337 | 11,510 | 11,300 | −1.82% |
| Pick | 16,783,401 | 15,451,523 | 2,445 | 2,578 | 2,445 | 2,362 | −3.41% |
| Grasp near goal | 21,994,226 | 19,650,314 | 3,072 | 3,066 | 3,072 | 2,821 | −8.16% |
| Grasped | 23,153,844 | 20,821,973 | 3,027 | 3,582 | 3,027 | 2,903 | −4.10% |
| Near grasp | 83,320,344 | 81,790,376 | 15,650 | 20,663 | 15,650 | 15,544 | −0.68% |

**Training count difference across the 35 cells**

| Failure group | Net count | From changes in action counts | From changes in failure rates |
|---|---:|---:|---:|
| All failures | +13,775 | +3,385 | +10,390 |
| Safety | +8,681 | +2,936 | +5,745 |
| Of which by action 5 | −419 | +821 | −1,240 |
| Pure timeout | +5,094 | +449 | +4,645 |

**Paired validation**

| Start | Trials | 53k failures | Ordinary failures | Method failures | Gained | Lost | Net | Extra early | Extra later | Extra timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 4,762 | 61 | 50 | 60 | 39 | 49 | -10 | 0 | -1 | +11 |
| Assembled | 4,139 | 8 | 10 | 5 | 5 | 0 | +5 | -1 | -3 | -1 |
| Near assembly | 1,995 | 72 | 60 | 63 | 43 | 46 | -3 | +3 | -1 | +1 |
| Pick | 1,139 | 19 | 9 | 15 | 7 | 13 | -6 | 0 | +1 | +5 |
| Grasp near goal | 1,817 | 18 | 8 | 6 | 8 | 6 | +2 | 0 | -1 | -1 |
| Grasped | 1,870 | 13 | 13 | 6 | 11 | 4 | +7 | 0 | -8 | +1 |
| Near grasp | 4,758 | 80 | 90 | 69 | 71 | 50 | +21 | -9 | -9 | -3 |

### Splits with averaged returns

**Training exposure**

| Start | Ordinary actions | Method actions | Ordinary failures | Method failures | Ordinary reset ESS | Method reset ESS | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 85,514,424 | 81,127,237 | 13,025 | 16,298 | 13,025 | 12,134 | −6.84% |
| Assembled | 2,705,945 | 2,649,392 | 846 | 872 | 846 | 727 | −14.08% |
| Near assembly | 28,671,816 | 40,531,795 | 11,510 | 15,681 | 11,510 | 11,016 | −4.29% |
| Pick | 16,783,401 | 15,446,372 | 2,445 | 2,460 | 2,445 | 2,266 | −7.33% |
| Grasp near goal | 21,994,226 | 19,587,191 | 3,072 | 2,951 | 3,072 | 2,734 | −11.00% |
| Grasped | 23,153,844 | 20,774,729 | 3,027 | 3,112 | 3,027 | 2,658 | −12.18% |
| Near grasp | 83,320,344 | 82,027,284 | 15,650 | 19,317 | 15,650 | 14,438 | −7.74% |

**Training count difference across the 35 cells**

| Failure group | Net count | From changes in action counts | From changes in failure rates |
|---|---:|---:|---:|
| All failures | +11,116 | +3,370 | +7,746 |
| Safety | +7,376 | +2,908 | +4,468 |
| Of which by action 5 | −623 | +863 | −1,486 |
| Pure timeout | +3,740 | +462 | +3,278 |

**Paired validation**

| Start | Trials | 53k failures | Ordinary failures | Method failures | Gained | Lost | Net | Extra early | Extra later | Extra timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 4,762 | 61 | 50 | 49 | 41 | 40 | +1 | 0 | -3 | +2 |
| Assembled | 4,139 | 8 | 10 | 6 | 5 | 1 | +4 | 0 | -3 | -1 |
| Near assembly | 1,995 | 72 | 60 | 59 | 41 | 40 | +1 | +7 | -7 | -1 |
| Pick | 1,139 | 19 | 9 | 7 | 9 | 7 | +2 | 0 | -2 | 0 |
| Grasp near goal | 1,817 | 18 | 8 | 5 | 8 | 5 | +3 | 0 | -2 | -1 |
| Grasped | 1,870 | 13 | 13 | 12 | 12 | 11 | +1 | -1 | 0 | 0 |
| Near grasp | 4,758 | 80 | 90 | 72 | 78 | 60 | +18 | -8 | -6 | -4 |

### Five slots with no clean completion in the ordinary run under splitting

We identified five slots using the ordinary training run alone. The same worker and slot IDs apply to every row. A slot with no observed success may still be solvable. Identifying the slots on one arm favors seeing improvement on another. This check is descriptive and all slots remain in the primary result.

| Training run | Actions at five slots | Clean | Failures | Share of failures | Share of actions | Share of weight | Share of loss coefficient | Other failures | Other root ESS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 6,173 | 0 | 1,381 | 2.79% | 0.00235% | 2.786% | 2.786% | 48,194 | 48,194 |
| Limited splits | 6,885 | 0 | 1,561 | 2.46% | 0.00263% | 2.830% | 2.829% | 61,789 | 46,217 |
| Averaged returns | 7,140 | 0 | 1,594 | 2.63% | 0.00272% | 2.927% | 2.926% | 59,097 | 44,550 |

| Method vs ordinary | Change in failures | At five slots | At all other slots | Fraction of increase at five slots |
|---|---:|---:|---:|---:|
| Limited splits | 13,775 | 180 | 13,595 | 1.31% |
| Averaged returns | 11,116 | 213 | 10,903 | 1.92% |

Weight uses the collection weights of failing transitions. Loss coefficient uses those same weights after the rollout normalization and precision conversion used in PPO. Other root ESS combines the loss coefficients by original start for the remaining 16,379 slots. [The calculation](fixed_slots.py) also records each slot and checks the partition against the full totals. A fraction is shown only when total failures increased.

The [underlying counts](searchScreenStarts.json) include all 35 combinations of task and starting type. Regenerate from the archived records and public summaries with the following CPU command.

    ./pyfast "$a/start_groups.py" "$root" searchScreen > searchScreenStarts.json

## 1,000 updates with per-action safety splits

For per-action splits, the issued count includes all physical resets. The actual start count subtracts new slots used for copies and unused resets after the last step. The table below counts actions and failure terminals from real trajectories.

| Initial state | Proposals | Replaced by copies | Unused at cutoff | Actual starts | Action share |
|---|---:|---:|---:|---:|---:|
| Random | 859,232 | 374,766 | 33 | 484,433 | 25.19% |
| Assembled | 785,458 | 343,110 | 24 | 442,324 | 0.70% |
| Near assembly | 391,227 | 172,676 | 11 | 218,540 | 32.46% |
| Pick | 221,405 | 97,354 | 8 | 124,043 | 3.83% |
| Grasp near goal | 363,574 | 158,994 | 9 | 204,571 | 4.45% |
| Grasped | 359,741 | 157,426 | 11 | 202,304 | 5.04% |
| Near grasp | 922,355 | 403,292 | 26 | 519,037 | 28.33% |
| All | 3,902,992 | 1,707,618 | 122 | 2,195,252 | 100.00% |

### Per-action splits

**Training exposure**

| Start | Ordinary actions | Method actions | Ordinary failures | Method failures | Ordinary reset ESS | Method reset ESS | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 85,514,424 | 66,031,813 | 13,025 | 34,553 | 13,025 | 7,712 | −40.79% |
| Assembled | 2,705,945 | 1,846,994 | 846 | 962 | 846 | 368 | −56.56% |
| Near assembly | 28,671,816 | 85,082,847 | 11,510 | 41,301 | 11,510 | 8,034 | −30.20% |
| Pick | 16,783,401 | 10,031,908 | 2,445 | 2,789 | 2,445 | 1,461 | −40.23% |
| Grasp near goal | 21,994,226 | 11,678,454 | 3,072 | 2,787 | 3,072 | 1,689 | −45.02% |
| Grasped | 23,153,844 | 13,218,715 | 3,027 | 5,738 | 3,027 | 1,922 | −36.50% |
| Near grasp | 83,320,344 | 74,253,269 | 15,650 | 40,312 | 15,650 | 9,566 | −38.87% |

**Training count difference across the 35 cells**

| Failure group | Net count | From changes in action counts | From changes in failure rates |
|---|---:|---:|---:|
| All failures | +78,867 | +13,949 | +64,918 |
| Safety | +59,700 | +15,054 | +44,646 |
| Of which by action 5 | +1,938 | +3,902 | −1,964 |
| Pure timeout | +19,167 | −1,105 | +20,272 |

**Paired validation**

| Start | Trials | 53k failures | Ordinary failures | Method failures | Gained | Lost | Net | Extra early | Extra later | Extra timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 4,762 | 61 | 50 | 55 | 40 | 45 | -5 | 0 | +1 | +4 |
| Assembled | 4,139 | 8 | 10 | 6 | 5 | 1 | +4 | -1 | -2 | -1 |
| Near assembly | 1,995 | 72 | 60 | 66 | 44 | 50 | -6 | +5 | -2 | +3 |
| Pick | 1,139 | 19 | 9 | 10 | 7 | 8 | -1 | 0 | -3 | +4 |
| Grasp near goal | 1,817 | 18 | 8 | 4 | 8 | 4 | +4 | 0 | -2 | -2 |
| Grasped | 1,870 | 13 | 13 | 11 | 13 | 11 | +2 | -1 | -3 | +2 |
| Near grasp | 4,758 | 80 | 90 | 68 | 71 | 49 | +22 | -9 | -1 | -12 |

### Five slots with no clean completion in the ordinary run under per-action splits

We identified five slots using the ordinary training run alone. The same worker and slot IDs apply to every row. A slot with no observed success may still be solvable. Identifying the slots on one arm favors seeing improvement on another. This check is descriptive and all slots remain in the primary result.

| Training run | Actions at five slots | Clean | Failures | Share of failures | Share of actions | Share of weight | Share of loss coefficient | Other failures | Other root ESS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 6,173 | 0 | 1,381 | 2.79% | 0.00235% | 2.786% | 2.786% | 48,194 | 48,194 |
| Per-action splits | 16,209 | 0 | 3,268 | 2.54% | 0.00618% | 2.440% | 2.437% | 125,174 | 29,731 |

| Method vs ordinary | Change in failures | At five slots | At all other slots | Fraction of increase at five slots |
|---|---:|---:|---:|---:|
| Per-action splits | 78,867 | 1,887 | 76,980 | 2.39% |

Weight uses the collection weights of failing transitions. Loss coefficient uses those same weights after the rollout normalization and precision conversion used in PPO. Other root ESS combines the loss coefficients by original start for the remaining 16,379 slots. [The calculation](fixed_slots.py) also records each slot and checks the partition against the full totals. A fraction is shown only when total failures increased.

The [underlying counts](scoreScreenStarts.json) include all 35 combinations of task and starting type. Regenerate from the archived records and public summaries with the following CPU command.

    ./pyfast "$a/start_groups.py" "$root" scoreScreen > scoreScreenStarts.json

## 1,000 updates with adaptive resets

### Adaptive resets

**Training exposure**

| Start | Ordinary actions | Method actions | Ordinary failures | Method failures | Ordinary reset ESS | Method reset ESS | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 85,514,424 | 83,777,455 | 13,025 | 21,758 | 13,025 | 15,849 | +21.68% |
| Assembled | 2,705,945 | 2,907,341 | 846 | 4,888 | 846 | 1,449 | +71.33% |
| Near assembly | 28,671,816 | 32,122,555 | 11,510 | 16,844 | 11,510 | 13,115 | +13.95% |
| Pick | 16,783,401 | 16,215,987 | 2,445 | 8,014 | 2,445 | 3,114 | +27.34% |
| Grasp near goal | 21,994,226 | 21,717,229 | 3,072 | 6,883 | 3,072 | 3,304 | +7.54% |
| Grasped | 23,153,844 | 22,621,740 | 3,027 | 3,536 | 3,027 | 3,261 | +7.75% |
| Near grasp | 83,320,344 | 82,781,693 | 15,650 | 19,042 | 15,650 | 16,771 | +7.16% |

**Training count difference across the 35 cells**

| Failure group | Net count | From changes in action counts | From changes in failure rates |
|---|---:|---:|---:|
| All failures | +31,390 | +704 | +30,686 |
| Safety | +27,116 | +615 | +26,501 |
| Of which by action 5 | +16,629 | +614 | +16,015 |
| Pure timeout | +4,274 | +89 | +4,185 |

**Paired validation**

| Start | Trials | 53k failures | Ordinary failures | Method failures | Gained | Lost | Net | Extra early | Extra later | Extra timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 4,762 | 61 | 50 | 59 | 40 | 49 | -9 | 0 | -2 | +11 |
| Assembled | 4,139 | 8 | 10 | 6 | 5 | 1 | +4 | -1 | -2 | -1 |
| Near assembly | 1,995 | 72 | 60 | 52 | 45 | 37 | +8 | +4 | -8 | -4 |
| Pick | 1,139 | 19 | 9 | 11 | 7 | 9 | -2 | 0 | +1 | +1 |
| Grasp near goal | 1,817 | 18 | 8 | 1 | 8 | 1 | +7 | 0 | -5 | -2 |
| Grasped | 1,870 | 13 | 13 | 16 | 12 | 15 | -3 | -1 | +1 | +3 |
| Near grasp | 4,758 | 80 | 90 | 71 | 74 | 55 | +19 | -4 | +3 | -18 |

### Five slots with no clean completion in the ordinary run under adaptive resets

We identified five slots using the ordinary training run alone. The same worker and slot IDs apply to every row. A slot with no observed success may still be solvable. Identifying the slots on one arm favors seeing improvement on another. This check is descriptive and all slots remain in the primary result.

| Training run | Actions at five slots | Clean | Failures | Share of failures | Share of actions | Share of weight | Share of loss coefficient | Other failures | Other root ESS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 6,173 | 0 | 1,381 | 2.79% | 0.00235% | 2.786% | 2.786% | 48,194 | 48,194 |
| Adaptive resets | 47,970 | 0 | 14,913 | 18.42% | 0.01830% | 2.981% | 2.978% | 66,052 | 53,419 |

| Method vs ordinary | Change in failures | At five slots | At all other slots | Fraction of increase at five slots |
|---|---:|---:|---:|---:|
| Adaptive resets | 31,390 | 13,532 | 17,858 | 43.11% |

Weight uses the collection weights of failing transitions. Loss coefficient uses those same weights after the rollout normalization and precision conversion used in PPO. Other root ESS combines the loss coefficients by original start for the remaining 16,379 slots. [The calculation](fixed_slots.py) also records each slot and checks the partition against the full totals. A fraction is shown only when total failures increased.

The [underlying counts](historyScreenStarts.json) include all 35 combinations of task and starting type. Regenerate from the archived records and public summaries with the following CPU command.

    ./pyfast "$a/start_groups.py" "$root" historyScreen > historyScreenStarts.json

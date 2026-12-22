# Can risk resampling improve five-task success?

We compare policies trained for the same number of simulator actions from the same 53,000 checkpoint and optimizer. The [screening and replication rules](SEARCH.md) were set before scoring. The [longer continuations](LONG.md) use the original entropy coefficient. The [adaptive reset plan](HISTORY.md) uses completed episodes from the current training run.

Selection results are exploratory. A confirmed gain requires two positive independent training pairs and a strictly positive lower endpoint for the average difference on four fresh tables. Even then the intervals exclude training variation. Additional attempts increase the chance of a favorable result. All screens remain in this record.

During engineering checks the two workers interleaved their action counts in the ordinary 36-update log. We retained that log, changed the writer to issue complete lines, and repeated the check. The original and repeated checks are excluded from the scores.

## Short screen

Safety splits with averaged continuation estimates led the three runs at 98.975%. The matched ordinary run achieved 98.828%. Of 20,480 paired trials, only the method succeeded in 194 and only ordinary succeeded in 164. The net improvement was 0.146 percentage points with a 95% interval of −0.044 to +0.340. All three arms used workers 66 and 67 and 262,144,000 actions each. The [selection record](choice45.json) fixes this method for independent replication.

![Comparison with the matched ordinary policy](searchScreen.png)

[中文图表](searchScreenCN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 20,209 | 98.677% | 206 | 65 | 16,917 | 20,205 |
| Ordinary, entropy 0.006 | 20,190 | 98.584% | 244 | 46 | 17,208 | 20,183 |
| Ordinary, entropy zero | 20,240 | 98.828% | 182 | 58 | 17,736 | 20,239 |
| Safety splits | 20,256 | 98.906% | 153 | 71 | 17,754 | 20,249 |
| Splits with averaged returns | 20,270 | 98.975% | 157 | 53 | 17,760 | 20,255 |

The early columns count clean completions by actions 100 and 350 on the same evaluation trajectories. The primary endpoint is action 375, or 15 seconds. Safety takes precedence over simultaneous timeout and assembly.

| Contrast | Won | Lost | Net | Change in pp [95% interval] |
|---|---:|---:|---:|---:|
| Ordinary, entropy zero vs 53,000 | 228 | 197 | 31 | +0.151 [-0.061, +0.352] |
| Ordinary, entropy zero vs Ordinary, entropy 0.006 | 237 | 187 | 50 | +0.244 [+0.029, +0.458] |
| Safety splits vs 53,000 | 230 | 183 | 47 | +0.229 [+0.023, +0.442] |
| Safety splits vs Ordinary, entropy 0.006 | 243 | 177 | 66 | +0.322 [+0.109, +0.531] |
| Safety splits vs Ordinary, entropy zero | 184 | 168 | 16 | +0.078 [-0.116, +0.278] |
| Splits with averaged returns vs 53,000 | 232 | 171 | 61 | +0.298 [+0.097, +0.491] |
| Splits with averaged returns vs Ordinary, entropy 0.006 | 251 | 171 | 80 | +0.391 [+0.185, +0.603] |
| Splits with averaged returns vs Ordinary, entropy zero | 194 | 164 | 30 | +0.146 [-0.044, +0.340] |
| Splits with averaged returns vs Safety splits | 181 | 167 | 14 | +0.068 [-0.120, +0.256] |

A win means only the first policy succeeded on the paired trial, a loss the reverse. Changes are percentage points. Intervals use paired resampling of observed initial slots within task. Each row uses one training run. The start and ordinary run at the default entropy coefficient are context for the matched comparisons.

| Policy | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|
| 53,000 | 98.779% | 99.048% | 99.390% | 99.390% | 96.777% |
| Ordinary, entropy 0.006 | 98.047% | 99.023% | 99.585% | 99.316% | 96.948% |
| Ordinary, entropy zero | 97.925% | 99.170% | 99.512% | 99.561% | 97.974% |
| Safety splits | 98.682% | 99.170% | 99.097% | 99.487% | 98.096% |
| Splits with averaged returns | 98.315% | 99.487% | 99.341% | 99.561% | 98.169% |

Each task contributes 4,096 trials.

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Ordinary, entropy zero vs 53,000 | +1.196 [+0.506, +1.875] | -0.110 [-0.306, +0.079] |
| Ordinary, entropy zero vs Ordinary, entropy 0.006 | +1.025 [+0.342, +1.712] | +0.049 [-0.158, +0.252] |
| Safety splits vs 53,000 | +1.318 [+0.625, +2.030] | -0.043 [-0.238, +0.156] |
| Safety splits vs Ordinary, entropy 0.006 | +1.147 [+0.463, +1.837] | +0.116 [-0.081, +0.311] |
| Safety splits vs Ordinary, entropy zero | +0.122 [-0.450, +0.691] | +0.067 [-0.132, +0.270] |
| Splits with averaged returns vs 53,000 | +1.392 [+0.706, +2.039] | +0.024 [-0.165, +0.208] |
| Splits with averaged returns vs Ordinary, entropy 0.006 | +1.221 [+0.524, +1.913] | +0.183 [-0.007, +0.373] |
| Splits with averaged returns vs Ordinary, entropy zero | +0.195 [-0.385, +0.770] | +0.134 [-0.056, +0.334] |
| Splits with averaged returns vs Safety splits | +0.073 [-0.481, +0.632] | +0.067 [-0.132, +0.264] |

These are descriptive contrasts. The second column pools trials of the connector task and the third averages the other four tasks equally in every resample. The primary metric uses all five tasks.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary, entropy zero | 49,575 | 38,426 | 11,149 | 49,575 | 49,575 | 0.3050 | 13.078% |
| Safety splits | 63,350 | 47,107 | 16,243 | 53,588 | 47,475 | 0.3093 | 12.771% |
| Splits with averaged returns | 60,691 | 45,802 | 14,889 | 51,631 | 45,811 | 0.3053 | 13.024% |

Training failures count terminal transitions. Failure roots count separate episode starts with at least one failure. Root ESS is the Kish effective sample size after adding the normalized loss coefficients of failures that share an episode start. It measures weight concentration. It cannot establish the independence or quality of the updates. Arm SD is the average of the seven final action standard deviations. Above 0.9 counts the fraction of training actions exceeding at least one arm limit used at evaluation. The training commands were uncapped.

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Safety splits | 24 | 17 | 117 | 94 | 43 | 57 | 2 | 3 | 16 | 0.19 |
| Averaged returns | 21 | 18 | 122 | 99 | 51 | 47 | 1 | 2 | 30 | 0.06 |
| Ordinary, zero vs 0.006 | 25 | 23 | 173 | 115 | 39 | 49 | 5 | 3 | 50 | −3.45 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion. The final row compares the two ordinary runs and does not measure a resampling effect.

[All transitions by task and against the starting policy](searchScreenOutcomes.json) come from [search_outcomes.py](search_outcomes.py).

<details>

<summary>Action limits and learning diagnostics</summary>

| Policy | Test actions | Above cap | Mean above cap | Expected | At initial SD | Scale change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 1,184,170 | 16.39% | 15.29% | 16.38% | 18.98% | −2.601 |
| Safety splits | 1,191,458 | 16.28% | 15.25% | 16.29% | 18.72% | −2.436 |
| Averaged returns | 1,186,644 | 16.70% | 15.54% | 16.73% | 19.25% | −2.523 |

The [action diagnostic](action_tail.py) uses all actions before termination on the capped validation trajectories. A row exceeds the limit if any arm joint does. Mean above cap checks the policy mean alone. Expected integrates over the learned Gaussian. The next column holds the observed states and means fixed and substitutes the seven standard deviations of the starting policy. The last column subtracts that rate from the expected rate. This one-step calculation leaves later states unchanged.

| Updates | Ordinary SD | Safety splits SD | Averaged returns SD | Ordinary above cap | Safety splits above cap | Averaged returns above cap |
|---|---:|---:|---:|---:|---:|---:|
| 200 | 0.4397 | 0.4376 | 0.4373 | 10.10% | 10.16% | 10.13% |
| 400 | 0.3884 | 0.3896 | 0.3883 | 12.18% | 11.90% | 12.14% |
| 600 | 0.3519 | 0.3533 | 0.3536 | 13.38% | 13.17% | 13.36% |
| 800 | 0.3249 | 0.3283 | 0.3262 | 14.55% | 13.99% | 14.31% |
| 1,000 | 0.3050 | 0.3093 | 0.3053 | 15.19% | 14.62% | 15.19% |

The second table returns to uncapped training. SD gives the arm standard deviation at each checkpoint. The percentages cover the preceding 200 updates.

| Workers | Forks with an eligible prefix | Copies | Mean absolute change |
|---|---:|---:|---:|
| 66/67 | 198,740 | 252,646 | 0.010399 |

At each fork inside a rollout, compare the mean of the child advantages to the continuing source advantage. These values precede standardization. The [return calculation](fork_returns.py) propagates that change backward into earlier transitions. The row excludes forks at rollout boundaries.

</details>

Against ordinary PPO with the same zero entropy coefficient, the selected arm had 25 fewer safety failures and five fewer pure timeouts. Relative to ordinary, large gear gained 16 successes, 16 mm peg gained 13, 12 mm peg lost seven, 8 mm rod was unchanged and RJ45 gained eight. Against 53,000 the selected arm gained 61, of which 57 were on RJ45. The difference between the two ordinary arms was larger than the difference between the selected method and its matched control.

Both resampling arms collected more failures than the ordinary run. In the selected arm, 60,691 failures came from 51,631 starts. Their normalized coefficients gave an effective sample size of 45,811, below 49,575 in ordinary PPO. This screen does not establish an increase in effective failure coverage. The [longer continuation](EXTENSION.md) is a separate experiment on the same development data.

[Machine-readable screening report](searchScreen.json). The [breakdown by starting type](STARTS.md) compares exposure and final outcomes. The audit uses [search_training.py](search_training.py), [search_screen.py](search_screen.py) and [search_scoring.py](search_scoring.py).

## Independent replication

**The selected method did not pass replication.** With the entropy bonus disabled, ordinary PPO averaged 98.937% and safety splits with averaged returns reached 98.954%. The average difference was +0.017 percentage points (95% interval −0.050 to +0.084). The first training pair lost 36 successes and the second gained 64. Both conditions for confirmation failed. Each of four runs used 262,144,000 training actions and each of five policies faced 81,920 paired trials. We found no duplicate task and initial-state vectors across the 32,768 new test slots, 32,768 new training slots and 352,256 historical slots.

![Comparison with the matched ordinary policy](confirm45.png)

[中文图表](confirm45CN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 80,863 | 98.710% | 864 | 193 | 67,305 | 80,827 |
| 70/71 Ordinary, entropy zero | 81,081 | 98.976% | 559 | 280 | 70,802 | 81,053 |
| 70/71 Splits with averaged returns | 81,045 | 98.932% | 629 | 246 | 70,981 | 81,020 |
| 72/73 Ordinary, entropy zero | 81,017 | 98.898% | 670 | 233 | 71,263 | 81,001 |
| 72/73 Splits with averaged returns | 81,081 | 98.976% | 628 | 211 | 71,129 | 81,055 |

The early columns count clean completions by actions 100 and 350 on the same evaluation trajectories. The primary endpoint is action 375, or 15 seconds. Safety takes precedence over simultaneous timeout and assembly.

| Contrast | Change in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | -0.044 [-0.140, +0.052] | -0.354 | +0.037 | -0.049 | +0.049 | +0.098 |
| Pair 2 | +0.078 [-0.016, +0.174] | 0.000 | -0.049 | +0.220 | +0.146 | +0.073 |
| Equal average | +0.017 [-0.050, +0.084] | -0.177 | -0.006 | +0.085 | +0.098 | +0.085 |
| Method vs 53,000 | +0.244 [+0.152, +0.333] | -0.256 | +0.061 | +0.150 | +0.183 | +1.083 |
| Ordinary vs 53,000 | +0.227 [+0.137, +0.317] | -0.079 | +0.067 | +0.064 | +0.085 | +0.998 |

The first two rows subtract ordinary from the selected method within each training pair. The third row averages them equally. Task columns show changes in percentage points. Average comparisons to the unmodified policy use those same four new tables.

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Pair 1 | +0.098 [-0.166, +0.368] | -0.079 [-0.175, +0.014] |
| Pair 2 | +0.073 [-0.217, +0.352] | +0.079 [-0.018, +0.177] |
| Equal average | +0.085 [-0.109, +0.274] | 0.000 [-0.070, +0.067] |
| Method vs 53,000 | +1.083 [+0.782, +1.389] | +0.034 [-0.053, +0.120] |
| Ordinary vs 53,000 | +0.998 [+0.698, +1.300] | +0.034 [-0.050, +0.118] |

These are descriptive contrasts. The second column pools trials of the connector task and the third averages the other four tasks equally in every resample. The primary metric uses all five tasks.

| Table | Pair 1 won | Lost | Net | Pair 2 won | Lost | Net | Mean pp omitting table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2451000 | 174 | 152 | 22 | 189 | 155 | 34 | -0.023 |
| 2451100 | 152 | 171 | -19 | 191 | 156 | 35 | +0.010 |
| 2451200 | 154 | 199 | -45 | 184 | 159 | 25 | +0.039 |
| 2451300 | 155 | 149 | 6 | 149 | 179 | -30 | +0.042 |

Removing one table at a time is descriptive. The registered decision uses all four tables and both pairs. The 95% paired intervals resample starting slots within table and task and exclude variation across training runs.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 70/71 Ordinary, entropy zero | 45,438 | 35,204 | 10,234 | 45,438 | 45,438 | 0.3041 | 13.103% |
| 70/71 Splits with averaged returns | 60,487 | 44,075 | 16,412 | 50,705 | 44,986 | 0.3066 | 12.333% |
| 72/73 Ordinary, entropy zero | 47,705 | 37,798 | 9,907 | 47,705 | 47,705 | 0.3067 | 13.145% |
| 72/73 Splits with averaged returns | 61,518 | 47,619 | 13,899 | 52,691 | 46,757 | 0.3067 | 12.526% |

Training failures count terminal transitions. Failure roots count separate episode starts with at least one failure. Root ESS is the Kish effective sample size after adding the normalized loss coefficients of failures that share an episode start. It measures weight concentration. It cannot establish the independence or quality of the updates. Arm SD is the average of the seven final action standard deviations. Above 0.9 counts the fraction of training actions exceeding at least one arm limit used at evaluation. The training commands were uncapped.

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair 1 | 70 | 116 | 337 | 364 | 228 | 191 | 7 | 4 | -36 | −0.21 |
| Pair 2 | 118 | 85 | 396 | 387 | 199 | 177 | 2 | 2 | 64 | 0.20 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](confirm45Outcomes.json) come from [search_outcomes.py](search_outcomes.py).

<details>

<summary>Action limits and learning diagnostics</summary>

| Workers | Forks with an eligible prefix | Copies | Mean absolute change |
|---|---:|---:|---:|
| 70/71 | 198,370 | 252,148 | 0.010201 |
| 72/73 | 198,072 | 253,242 | 0.010773 |

At each fork inside a rollout, compare the mean of the child advantages to the continuing source advantage. These values precede standardization. The [return calculation](fork_returns.py) propagates that change backward into earlier transitions. The row excludes forks at rollout boundaries.

</details>

The two pairs gained 16 and 12 clean completions on RJ45. The other four tasks canceled in the average. In the first pair, large gear alone lost 58. Of that deficit, 28 came from the net switch between clean success and a safety failure by the fifth action, 18 from later safety failures and 12 from timeouts. The second pair broke even on large gear. Across tasks, the method averaged 28 fewer timeouts and 14 more safety failures per 81,920 trials. The gain changes sign when the first table is omitted.

Relative to the starting policy at 98.710%, ordinary gained 0.227 percentage points and the method gained 0.244. The method collected 33.1% and 29.0% more training failures in the two pairs. After combining failures from the same episode start, their loss ESS fell by 1.0% and 2.0%. We retired all four tables from further confirmation. The [longer continuation](EXTENSION.md) uses the original screening pair. The next [adaptive reset test](HISTORY.md) changes the initial-state distribution using a run's own completed episodes.

[Selection lock](choice45.json) and [full replication report](confirm45.json) produced with [search_confirm.py](search_confirm.py).

### Did both training pairs improve on the same starts?

Of 30,044 distinct starts drawn on the four tables, 242 had a nonzero net change in both training pairs. The directions agreed for 121 and disagreed for 121. On RJ45 both models gained overall, but only 19 slots gained in both pairs and 17 lost in both.

| Task | Observed slots | Gain twice | Lose twice | Opposite | Change in one pair | Tie twice | Net trials 1 | Net trials 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Large gear | 5,968 | 19 | 26 | 26 | 363 | 5,534 | −58 | 0 |
| 16 mm peg | 5,805 | 6 | 9 | 12 | 266 | 5,512 | +6 | −8 |
| 12 mm peg | 5,989 | 5 | 3 | 9 | 238 | 5,734 | −8 | +36 |
| 8 mm rod | 6,175 | 12 | 5 | 11 | 193 | 5,954 | +8 | +24 |
| RJ45 | 6,107 | 19 | 17 | 63 | 621 | 5,387 | +16 | +12 |
| All | 30,044 | 61 | 60 | 121 | 1,681 | 28,121 | −36 | +64 |

A slot identifies one initial state within a specific table. We added the paired changes in clean completion over all trials for that slot, separately for each training pair. A tie includes cases where gains and losses cancel. The middle five columns count distinct slots. The last two count net gains in trials and give each trial its original weight.

The large gear deficit of 58 in pair one was spread across all four tables (−1, −14, −19 and −24). Among 5,968 slots, 149 lost and 103 gained. No slot lost more than four. Near-assembly starts had 29 more early safety failures in pair one and two fewer in pair two. Near-grasp starts lost successes in both pairs, with eight and five more timeouts respectively.

| Gear start | Trials | Net 1 | Early 1 | Later 1 | Timeout 1 | Net 2 | Early 2 | Later 2 | Timeout 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 3,353 | −15 | +2 | +11 | +2 | 0 | −1 | −3 | +4 |
| Assembled | 3,338 | +1 | −1 | 0 | 0 | +1 | 0 | −1 | 0 |
| Near assembly | 2,411 | −27 | +29 | −3 | +1 | +6 | −2 | −3 | −1 |
| Pick | 1,230 | −2 | 0 | +2 | 0 | −1 | 0 | +1 | 0 |
| Grasped near goal | 1,366 | −3 | −2 | +5 | 0 | +2 | 0 | −2 | 0 |
| Grasped | 1,341 | −5 | −2 | +6 | +1 | +7 | −3 | −4 | 0 |
| Near grasp | 3,345 | −7 | 0 | −1 | +8 | −15 | +8 | +2 | +5 |
| All gear | 16,384 | −58 | +26 | +20 | +12 | 0 | +2 | −10 | +8 |

Early and later columns show the change in counts of safety failures through action five and after action five. Timeout counts only pure timeouts. The three columns include switches between failure types and add up to the negative of the net gain. In contrast, the transition table above counts gains and losses only when one policy finishes cleanly.

This analysis uses already scored tables and is descriptive. Few action draws per slot limit what a change of sign implies. The [full record](confirm45Cells.json) covers all 35 combinations of task and starting type. To reproduce it from the original trial records, run the [breakdown](replication_cells.py) with the replication summary and its adjacent outcome file.

    ./pyfast "$a/replication_cells.py" "$root" "$a/confirm45.json" > confirm45Cells.json

### How much did the two training runs differ?

Each column of success counts uses the same 81,920 trials. The two runs per arm differ in both training random streams and initial-state catalogs. The separately selected run on workers 66/67 uses a different evaluation bank and is excluded here.

| Arm | 70/71 clean | 72/73 clean | Only second | Only first | Both fail | Second minus first, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 81,081 | 81,017 | 653 | 717 | 186 | −0.078 [−0.175, +0.019] |
| Method | 81,045 | 81,081 | 700 | 664 | 175 | +0.044 [−0.056, +0.141] |

The change in the method advantage between these two runs is +0.122 [−0.012, +0.257] percentage points. We computed both paired differences on each trial before drawing slots jointly. These intervals capture uncertainty in evaluation slots, conditional on the trained policies. Two training runs do not establish a general range for variation between seeds.

[Run comparison](confirm45Pairs.json) from [training_pairs.py](training_pairs.py). Reproduce after scoring all trials.

    ./pyfast "$a/training_pairs.py" "$root" "$a/confirm45.json" > confirm45Pairs.json

## Screening per-action safety splits

Per-action splitting reached **98.926%**, compared with **98.828%** for ordinary PPO. The difference of 20 successes in 20,480 trials qualifies for a fresh comparison. Its paired interval includes zero. The [registered allocation](SCORE.md) uses task-specific safety scores, at most eight branches per decision and at most 32 leaves per start. Both policies used 262,144,000 simulator actions and zero entropy bonus.

![Comparison with the matched ordinary policy](scoreScreen.png)

[中文图表](scoreScreenCN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 20,209 | 98.677% | 206 | 65 | 16,917 | 20,205 |
| Ordinary, entropy 0.006 | 20,190 | 98.584% | 244 | 46 | 17,208 | 20,183 |
| Ordinary, entropy zero | 20,240 | 98.828% | 182 | 58 | 17,736 | 20,239 |
| Per-action splits | 20,260 | 98.926% | 164 | 56 | 17,653 | 20,255 |

The early columns count clean completions by actions 100 and 350 on the same evaluation trajectories. The primary endpoint is action 375, or 15 seconds. Safety takes precedence over simultaneous timeout and assembly.

| Contrast | Won | Lost | Net | Change in pp [95% interval] |
|---|---:|---:|---:|---:|
| Ordinary, entropy zero vs 53,000 | 228 | 197 | 31 | +0.151 [-0.061, +0.352] |
| Ordinary, entropy zero vs Ordinary, entropy 0.006 | 237 | 187 | 50 | +0.244 [+0.029, +0.458] |
| Per-action splits vs 53,000 | 229 | 178 | 51 | +0.249 [+0.050, +0.451] |
| Per-action splits vs Ordinary, entropy 0.006 | 253 | 183 | 70 | +0.342 [+0.129, +0.564] |
| Per-action splits vs Ordinary, entropy zero | 188 | 168 | 20 | +0.098 [-0.093, +0.294] |

A win means only the first policy succeeded on the paired trial, a loss the reverse. Changes are percentage points. Intervals use paired resampling of observed initial slots within task. Each row uses one training run. The start and ordinary run at the default entropy coefficient are context for the matched comparisons.

| Policy | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|
| 53,000 | 98.779% | 99.048% | 99.390% | 99.390% | 96.777% |
| Ordinary, entropy 0.006 | 98.047% | 99.023% | 99.585% | 99.316% | 96.948% |
| Ordinary, entropy zero | 97.925% | 99.170% | 99.512% | 99.561% | 97.974% |
| Per-action splits | 98.145% | 99.243% | 99.561% | 99.487% | 98.193% |

Each task contributes 4,096 trials.

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Ordinary, entropy zero vs 53,000 | +1.196 [+0.506, +1.875] | -0.110 [-0.306, +0.079] |
| Ordinary, entropy zero vs Ordinary, entropy 0.006 | +1.025 [+0.342, +1.712] | +0.049 [-0.158, +0.252] |
| Per-action splits vs 53,000 | +1.416 [+0.753, +2.096] | -0.043 [-0.225, +0.147] |
| Per-action splits vs Ordinary, entropy 0.006 | +1.245 [+0.564, +1.948] | +0.116 [-0.088, +0.327] |
| Per-action splits vs Ordinary, entropy zero | +0.220 [-0.343, +0.790] | +0.067 [-0.130, +0.271] |

These are descriptive contrasts. The second column pools trials of the connector task and the third averages the other four tasks equally in every resample. The primary metric uses all five tasks.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary, entropy zero | 49,575 | 38,426 | 11,149 | 49,575 | 49,575 | 0.3050 | 13.078% |
| Per-action splits | 128,442 | 98,126 | 30,316 | 53,639 | 30,343 | 0.3232 | 11.035% |

Training failures count terminal transitions. Failure roots count separate episode starts with at least one failure. Root ESS is the Kish effective sample size after adding the normalized loss coefficients of failures that share an episode start. It measures weight concentration. It cannot establish the independence or quality of the updates. Arm SD is the average of the seven final action standard deviations. Above 0.9 counts the fraction of training actions exceeding at least one arm limit used at evaluation. The training commands were uncapped.

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Per-action splits | 28 | 23 | 113 | 98 | 47 | 47 | 3 | 5 | 20 | 0.62 |
| Ordinary, zero vs 0.006 | 25 | 23 | 173 | 115 | 39 | 49 | 5 | 3 | 50 | −3.45 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion. The final row compares the two ordinary runs and does not measure a resampling effect.

[All transitions by task and against the starting policy](scoreScreenOutcomes.json) come from [search_outcomes.py](search_outcomes.py).

<details>

<summary>Action limits and learning diagnostics</summary>

| Policy | Test actions | Above cap | Mean above cap | Expected | At initial SD | Scale change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 1,184,170 | 16.39% | 15.29% | 16.38% | 18.98% | −2.601 |
| Per-action splits | 1,197,141 | 15.71% | 14.51% | 15.70% | 18.11% | −2.402 |

The [action diagnostic](action_tail.py) uses all actions before termination on the capped validation trajectories. A row exceeds the limit if any arm joint does. Mean above cap checks the policy mean alone. Expected integrates over the learned Gaussian. The next column holds the observed states and means fixed and substitutes the seven standard deviations of the starting policy. The last column subtracts that rate from the expected rate. This one-step calculation leaves later states unchanged.

| Updates | Ordinary SD | Per-action splits SD | Ordinary above cap | Per-action splits above cap |
|---|---:|---:|---:|---:|
| 200 | 0.4397 | 0.4463 | 10.10% | 9.03% |
| 400 | 0.3884 | 0.4017 | 12.18% | 10.27% |
| 600 | 0.3519 | 0.3674 | 13.38% | 11.51% |
| 800 | 0.3249 | 0.3437 | 14.55% | 11.93% |
| 1,000 | 0.3050 | 0.3232 | 15.19% | 12.44% |

The second table returns to uncapped training. SD gives the arm standard deviation at each checkpoint. The percentages cover the preceding 200 updates.

| Workers | Forks with an eligible prefix | Copies | Mean absolute change |
|---|---:|---:|---:|
| 66/67 | 1,467,350 | 1,654,520 | 0.009851 |

At each fork inside a rollout, compare the mean of the child advantages to the continuing source advantage. These values precede standardization. The [return calculation](fork_returns.py) propagates that change backward into earlier transitions. The row excludes forks at rollout boundaries.

| Workers | Starts | Forks | Repeated forks | Copies | Capacity used | At batch boundary | Failure starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| 66/67 | 2,195,252 | 1,514,368 | 1,349,540 | 1,707,618 | 91.46% | 53,098 | 53,639 |

| Source counts | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 66/67 Requested | 243,171,494 | 6,802,270 | 3,118,195 | 1,704,964 | 1,076,517 | 744,813 | 486,663 | 1,136,214 |
| 66/67 After path cap | 253,785,108 | 3,121,158 | 668,687 | 390,295 | 152,979 | 55,199 | 22,899 | 44,805 |
| 66/67 Actual | 256,726,762 | 1,374,679 | 108,910 | 18,129 | 6,505 | 3,312 | 1,679 | 1,154 |

| Leaves per start | 1 | 2–4 | 5–8 | 9–16 | 17–31 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| 66/67 | 2,030,424 | 62,991 | 22,056 | 28,062 | 47,703 | 4,016 |

These are [per-action splits](SCORE.md). Positive-age source counts include the original. A count of one means no split. A repeated fork has a branched parent. Leaves include completed and active continuations at cutoff. The [audit](score_report.py) reconstructs every lane segment and [replays priorities](score_priority.py) from scores saved before assignment. At a batch boundary, no already trained prefix changes. Every new copy replaces a fresh reset and leaves the preceding episode intact.

| Worker pair and outcome | Total | No split | One action | 2–5 | 6–32 | Over 32 | D = 32 | D > 16 | Shared rollout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 66/67 safety | 98,126 | 14,776 | 8,761 | 20,825 | 35,309 | 18,455 | 31,263 | 63,249 | 47,311 |
| 66/67 timeout | 30,316 | 4,412 | 40 | 116 | 734 | 25,014 | 15,349 | 20,376 | 467 |

| Worker pair and outcome | Failure starts | With a split | Within 32 | Within 5 | Loss mass | Within 5 mass |
|---|---:|---:|---:|---:|---:|---:|
| 66/67 safety | 43,705 | 28,929 | 20,543 | 9,135 | 42673.2 | 4835.0 |
| 66/67 timeout | 13,231 | 8,819 | 136 | 31 | 12850.4 | 20.3 |

The [last split](score_distance.py) is measured separately for each failure path, including the terminal action. D is the path multiplier. D above 16 precludes another split. Shared rollout counts terminals for which the last fork and its prefix are in the same PPO rollout as the terminal. The second table counts distinct starts within each outcome. A start can contribute to both outcomes. Loss mass sums the coefficients on failure terminals for one epoch.

| Workers | Direct prefixes | Raw change | Standardized change | Standardized sign flips | Complete split starts | All succeeded | Mixed | All failed | Censored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [66/67](scorePrefix66U1000.json) | 1.245% | 7.158% | 7.104% | 0.096% | 164,189 | 129,838 | 33,016 | 1,335 | 639 |

The [prefix diagnostic](SCORE.md#what-does-averaging-the-continuations-change) follows only the original lane for the return estimate on the same observations and actions. Direct prefixes are the share of actions with a later fork on that lane in the same rollout before termination. The two changes are coefficient-weighted root mean square differences relative to the original magnitude. Sign flips use the same coefficients. Starts with any unfinished leaf at cutoff are reported as censored and omitted from the three outcome columns.

| Workers | Center shift in SD | Mean absolute shift | SD ratio | RMS change | Sign flips | Flips by weight | Zero on either side | Absolute signal on flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [66/67](advantageScore66U1000.json) | +0.006 | 0.011 | 0.875 | 0.134 | 1.428% | 1.557% | 0.000% | 0.030% |

The [normalization diagnostic](SEARCH.md#advantage-normalization-diagnostic) applies the sampling coefficients when centering and scaling the same raw advantages. Each worker rollout is reduced separately. The first two columns after the worker IDs measure the center shift in units of the original SD. RMS is the root mean squared change in standardized advantages under the loss weights. The last column is the share of weighted absolute advantage on actions whose sign would reverse. Training still uses ordinary standardization.

</details>

Safety failures fell from 182 to 164 and timeouts from 58 to 56. On paired trials the net change in successes came from transitions involving safety failures. Exactly 47 timeouts became clean successes and 47 clean successes became timeouts. Large gear and RJ45 each gained nine successes. Training produced 2.59 times as many terminal failures and 1.08 times as many starts with a failure. These quantities play no role in selection.

The [locked comparison](choiceScore49.json) uses fresh training pairs 78/79 and 80/81 on the second host. Each pair starts with its own ordinary control. The four new evaluation tables use seeds 2453000 through 2453300 in increments of 100. The earlier second-host comparison on 8741 remains a separate engineering check.

[Machine-readable screening report](scoreScreen.json). The [breakdown by starting type](STARTS.md) compares exposure and final outcomes. The audit uses [search_training.py](search_training.py), [search_screen.py](search_screen.py) and [search_scoring.py](search_scoring.py).

## Adaptive reset screen

Resampling starts using each slot’s recent failure rate and duration gave **20,264 clean successes versus 20,240 for ordinary PPO** on the first host. Both runs used the original reward, zero entropy bonus and 262,144,000 training actions. Half the reset probability stayed uniform within each task. The other half favored slots with high estimated failure probability per unit of time.

![Comparison with the matched ordinary policy](historyScreen.png)

[中文图表](historyScreenCN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 20,209 | 98.677% | 206 | 65 | 16,917 | 20,205 |
| Ordinary, entropy 0.006 | 20,190 | 98.584% | 244 | 46 | 17,208 | 20,183 |
| Ordinary, entropy zero | 20,240 | 98.828% | 182 | 58 | 17,736 | 20,239 |
| Adaptive resets | 20,264 | 98.945% | 168 | 48 | 17,711 | 20,260 |

The early columns count clean completions by actions 100 and 350 on the same evaluation trajectories. The primary endpoint is action 375, or 15 seconds. Safety takes precedence over simultaneous timeout and assembly.

| Contrast | Won | Lost | Net | Change in pp [95% interval] |
|---|---:|---:|---:|---:|
| Ordinary, entropy zero vs 53,000 | 228 | 197 | 31 | +0.151 [-0.061, +0.352] |
| Ordinary, entropy zero vs Ordinary, entropy 0.006 | 237 | 187 | 50 | +0.244 [+0.029, +0.458] |
| Adaptive resets vs 53,000 | 227 | 172 | 55 | +0.269 [+0.060, +0.477] |
| Adaptive resets vs Ordinary, entropy 0.006 | 254 | 180 | 74 | +0.361 [+0.150, +0.580] |
| Adaptive resets vs Ordinary, entropy zero | 191 | 167 | 24 | +0.117 [-0.074, +0.317] |

A win means only the first policy succeeded on the paired trial, a loss the reverse. Changes are percentage points. Intervals use paired resampling of observed initial slots within task. Each row uses one training run. The start and ordinary run at the default entropy coefficient are context for the matched comparisons.

| Policy | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|
| 53,000 | 98.779% | 99.048% | 99.390% | 99.390% | 96.777% |
| Ordinary, entropy 0.006 | 98.047% | 99.023% | 99.585% | 99.316% | 96.948% |
| Ordinary, entropy zero | 97.925% | 99.170% | 99.512% | 99.561% | 97.974% |
| Adaptive resets | 98.511% | 99.097% | 99.512% | 99.463% | 98.145% |

Each task contributes 4,096 trials.

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Ordinary, entropy zero vs 53,000 | +1.196 [+0.506, +1.875] | -0.110 [-0.306, +0.079] |
| Ordinary, entropy zero vs Ordinary, entropy 0.006 | +1.025 [+0.342, +1.712] | +0.049 [-0.158, +0.252] |
| Adaptive resets vs 53,000 | +1.367 [+0.711, +2.033] | -0.006 [-0.204, +0.190] |
| Adaptive resets vs Ordinary, entropy 0.006 | +1.196 [+0.527, +1.874] | +0.153 [-0.055, +0.364] |
| Adaptive resets vs Ordinary, entropy zero | +0.171 [-0.392, +0.768] | +0.104 [-0.094, +0.306] |

These are descriptive contrasts. The second column pools trials of the connector task and the third averages the other four tasks equally in every resample. The primary metric uses all five tasks.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary, entropy zero | 49,575 | 38,426 | 11,149 | 49,575 | 49,575 | 0.3050 | 13.078% |
| Adaptive resets | 80,965 | 65,542 | 15,423 | 80,965 | 56,394 | 0.3049 | 13.170% |

Training failures count terminal transitions. Failure roots count separate episode starts with at least one failure. Root ESS is the Kish effective sample size after adding the normalized loss coefficients of failures that share an episode start. It measures weight concentration. It cannot establish the independence or quality of the updates. Arm SD is the average of the seven final action standard deviations. Above 0.9 counts the fraction of training actions exceeding at least one arm limit used at evaluation. The training commands were uncapped.

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Adaptive resets | 24 | 21 | 118 | 105 | 49 | 41 | 0 | 2 | 24 | 0.29 |
| Ordinary, zero vs 0.006 | 25 | 23 | 173 | 115 | 39 | 49 | 5 | 3 | 50 | −3.45 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion. The final row compares the two ordinary runs and does not measure a resampling effect.

[All transitions by task and against the starting policy](historyScreenOutcomes.json) come from [search_outcomes.py](search_outcomes.py).

<details>

<summary>Action limits and learning diagnostics</summary>

| Policy | Test actions | Above cap | Mean above cap | Expected | At initial SD | Scale change (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 1,184,170 | 16.39% | 15.29% | 16.38% | 18.98% | −2.601 |
| Adaptive resets | 1,187,575 | 16.22% | 15.13% | 16.21% | 18.73% | −2.521 |

The [action diagnostic](action_tail.py) uses all actions before termination on the capped validation trajectories. A row exceeds the limit if any arm joint does. Mean above cap checks the policy mean alone. Expected integrates over the learned Gaussian. The next column holds the observed states and means fixed and substitutes the seven standard deviations of the starting policy. The last column subtracts that rate from the expected rate. This one-step calculation leaves later states unchanged.

| Updates | Ordinary SD | Adaptive resets SD | Ordinary above cap | Adaptive resets above cap |
|---|---:|---:|---:|---:|
| 200 | 0.4397 | 0.4366 | 10.10% | 10.47% |
| 400 | 0.3884 | 0.3866 | 12.18% | 12.29% |
| 600 | 0.3519 | 0.3506 | 13.38% | 13.58% |
| 800 | 0.3249 | 0.3238 | 14.55% | 14.38% |
| 1,000 | 0.3050 | 0.3049 | 15.19% | 15.13% |

The second table returns to uncapped training. SD gives the arm standard deviation at each checkpoint. The percentages cover the preceding 200 updates.

| Workers and arm | Raw failure ESS | Loss ESS | Safety loss ESS | Later safety loss ESS | Timeout loss ESS |
|---|---:|---:|---:|---:|---:|
| 66/67 Ordinary | 49,575 | 49,575 | 38,426 | 31,176 | 11,149 |
| 66/67 Adaptive resets | 56,444 | 56,394 | 42,512 | 33,561 | 13,886 |

Raw uses the initial importance ratio at the time the reset was issued. Loss uses the coefficient after normalization over the worker rollout. Later safety failures occur after action five. There are no branches in these arms.

| Workers | Candidate | Starts | Failures | Failure ESS | Safety ESS after five | Timeout ESS | Failures on flagged slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| [66/67](historyReplay66.json) | Actual | 4,574,076 | 80,273 | 56,086 | 33,315 | 13,895 | 16,196 |
| [66/67](historyReplay66.json) | Uniform replay | 4,501,692 | 46,165 | 46,165 | 29,220 | 11,255 | 1,488 |
| [66/67](historyReplay66.json) | With success factor | 4,576,782 | 62,354 | 54,721 | 32,915 | 13,375 | 4,311 |
| [66/67](historyReplay66.json) | Actual with PPO scaling | 4,574,076 | 80,273 | 56,036 | 33,293 | 13,886 | 16,196 |

The [equal-cost replay](HISTORY.md#equal-cost-replay-of-the-online-run) restricts all rows to starts that could run for 350 actions. The uniform and success-factor rows are projections, rounded to whole counts, holding the observed outcomes fixed. The success factor discounts states with a low estimated chance of success. A flagged slot had at least 32 previous observations and no successes in the available history when sampled. Flags have no effect on inclusion.

| Workers | Proposal | Raw | Raw, scaled | Standardized | Standardized, scaled |
|---|---:|---:|---:|---:|---:|
| [66/67](slotAdvantage66.json) | Uniform | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| [66/67](slotAdvantage66.json) | Failure score | 1.0042 | 0.9746 | 1.0047 | 0.9740 |
| [66/67](slotAdvantage66.json) | Advantage score | 0.9466 | 0.9533 | 0.9448 | 0.9519 |
| [66/67](slotAdvantage66.json) | Recorded PPO | — | 0.9745 | — | 0.9739 |

The [advantage comparison](HISTORY.md#does-the-failure-proposal-also-reduce-the-second-moment-of-the-advantage) gives second moments of the weighted advantages relative to uniform. Scaled projections divide by the squared mean weight per action in each time stratum. The recorded PPO row uses the actual per-rollout scaling. Only the failure score was used in training. The comparison omits gradients, clipping and feedback.

| Workers | Task | Median correlation | Clean | Failed | Weighted failure rate |
|---|---:|---:|---:|---:|---:|
| 66/67 | Large gear | 0.709 | 106,987 | 21,039 | 6.689% |
| 66/67 | 16 mm peg | 0.621 | 108,319 | 4,520 | 2.562% |
| 66/67 | 12 mm peg | 0.607 | 111,218 | 3,281 | 2.115% |
| 66/67 | 8 mm rod | 0.481 | 109,920 | 5,425 | 3.150% |
| 66/67 | RJ45 | 0.562 | 98,014 | 14,670 | 6.946% |

Correlation measures the relation between raw advantage scores and smoothed failure rates over slots in the same task. Counts use the top tenth of the latest available ranking on each worker, omitting the initial period without a ranking. The last column uses the original issue weights.

| Workers | Center shift in SD | Mean absolute shift | SD ratio | RMS change | Sign flips | Flips by weight | Zero on either side | Absolute signal on flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [66/67](advantageHistory66U1000.json) | +0.005 | 0.005 | 0.942 | 0.062 | 0.721% | 0.731% | 0.000% | 0.005% |

The [normalization diagnostic](SEARCH.md#advantage-normalization-diagnostic) applies the sampling coefficients when centering and scaling the same raw advantages. Each worker rollout is reduced separately. The first two columns after the worker IDs measure the center shift in units of the original SD. RMS is the root mean squared change in standardized advantages under the loss weights. The last column is the share of weighted absolute advantage on actions whose sign would reverse. Training still uses ordinary standardization.

</details>

The large gear gained 24 clean successes. The remaining four tasks summed to zero (−3, 0, −4 and +7). Safety failures fell by 14 and pure timeouts by 10. Adaptive resets collected 63% more failures during training. After loss weighting the effective count rose by 14%. The measured second moment of the scaled standardized advantages in the completed cohorts was 0.974 times the uniform projection. This diagnostic alone cannot predict policy improvement.

The [locked replication](choiceHistory45.json) uses two new training pairs and four new evaluation tables. The paired interval includes zero. The [second host](parallelStudy.json) also gained 24 successes on this table using the same seeds. Both observations belong to development. Neither counts toward replication.

[Machine-readable screening report](historyScreen.json). The [breakdown by starting type](STARTS.md) compares exposure and final outcomes. The audit uses [search_training.py](search_training.py), [search_screen.py](search_screen.py) and [search_scoring.py](search_scoring.py).

## Independent replication of per-action safety splits

Both independent training pairs fell short of ordinary PPO. Per-action safety splits averaged 98.911% against 99.014%, a difference of −0.103 percentage points. The paired 95% interval was −0.169 to −0.035. The development gain of 20 successes did not replicate.

![Comparison with the matched ordinary policy](confirmScore49.png)

[中文图表](confirmScore49CN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 80,841 | 98.683% | 873 | 206 | 67,366 | 80,809 |
| 78/79 Ordinary, entropy zero | 81,103 | 99.003% | 620 | 197 | 71,228 | 81,084 |
| 78/79 Per-action splits | 81,048 | 98.936% | 664 | 208 | 71,055 | 81,023 |
| 80/81 Ordinary, entropy zero | 81,121 | 99.025% | 602 | 197 | 71,544 | 81,109 |
| 80/81 Per-action splits | 81,008 | 98.887% | 651 | 261 | 70,917 | 80,986 |

The early columns count clean completions by actions 100 and 350 on the same evaluation trajectories. The primary endpoint is action 375, or 15 seconds. Safety takes precedence over simultaneous timeout and assembly.

| Contrast | Change in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | -0.067 [-0.161, +0.027] | -0.085 | +0.116 | 0.000 | -0.134 | -0.232 |
| Pair 2 | -0.138 [-0.233, -0.041] | -0.043 | +0.110 | -0.073 | -0.153 | -0.531 |
| Equal average | -0.103 [-0.169, -0.035] | -0.064 | +0.113 | -0.037 | -0.143 | -0.381 |
| Method vs 53,000 | +0.228 [+0.138, +0.317] | -0.162 | +0.168 | +0.027 | -0.043 | +1.151 |
| Ordinary vs 53,000 | +0.331 [+0.241, +0.417] | -0.098 | +0.055 | +0.064 | +0.101 | +1.532 |

The first two rows subtract ordinary from the selected method within each training pair. The third row averages them equally. Task columns show changes in percentage points. Average comparisons to the unmodified policy use those same four new tables.

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Pair 1 | -0.232 [-0.511, +0.051] | -0.026 [-0.122, +0.068] |
| Pair 2 | -0.531 [-0.822, -0.232] | -0.040 [-0.135, +0.054] |
| Equal average | -0.381 [-0.585, -0.166] | -0.033 [-0.101, +0.032] |
| Method vs 53,000 | +1.151 [+0.856, +1.450] | -0.002 [-0.085, +0.079] |
| Ordinary vs 53,000 | +1.532 [+1.238, +1.817] | +0.031 [-0.052, +0.112] |

These are descriptive contrasts. The second column pools trials of the connector task and the third averages the other four tasks equally in every resample. The primary metric uses all five tasks.

| Table | Pair 1 won | Lost | Net | Pair 2 won | Lost | Net | Mean pp omitting table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2453000 | 129 | 168 | -39 | 143 | 204 | -61 | -0.055 |
| 2453100 | 155 | 174 | -19 | 134 | 163 | -29 | -0.098 |
| 2453200 | 162 | 191 | -29 | 165 | 191 | -26 | -0.092 |
| 2453300 | 184 | 152 | 32 | 169 | 166 | 3 | -0.165 |

Removing one table at a time is descriptive. The registered decision uses all four tables and both pairs. The 95% paired intervals resample starting slots within table and task and exclude variation across training runs.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 78/79 Ordinary, entropy zero | 48,895 | 38,192 | 10,703 | 48,895 | 48,895 | 0.3037 | 14.000% |
| 78/79 Per-action splits | 131,675 | 101,346 | 30,329 | 53,382 | 29,744 | 0.3175 | 11.344% |
| 80/81 Ordinary, entropy zero | 47,236 | 38,059 | 9,177 | 47,236 | 47,236 | 0.3006 | 13.171% |
| 80/81 Per-action splits | 131,099 | 100,466 | 30,633 | 53,172 | 29,501 | 0.3229 | 11.074% |

Training failures count terminal transitions. Failure roots count separate episode starts with at least one failure. Root ESS is the Kish effective sample size after adding the normalized loss coefficients of failures that share an episode start. It measures weight concentration. It cannot establish the independence or quality of the updates. Arm SD is the average of the seven final action standard deviations. Above 0.9 counts the fraction of training actions exceeding at least one arm limit used at evaluation. The training commands were uncapped.

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair 1 | 104 | 88 | 360 | 423 | 166 | 174 | 4 | 1 | -55 | 0.28 |
| Pair 2 | 84 | 84 | 372 | 424 | 155 | 216 | 6 | 3 | -113 | 0.73 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](confirmScore49Outcomes.json) come from [search_outcomes.py](search_outcomes.py).

<details>

<summary>Action limits and learning diagnostics</summary>

| Workers | Forks with an eligible prefix | Copies | Mean absolute change |
|---|---:|---:|---:|
| 78/79 | 1,493,615 | 1,688,727 | 0.009538 |
| 80/81 | 1,473,743 | 1,670,918 | 0.010038 |

At each fork inside a rollout, compare the mean of the child advantages to the continuing source advantage. These values precede standardization. The [return calculation](fork_returns.py) propagates that change backward into earlier transitions. The row excludes forks at rollout boundaries.

| Workers | Starts | Forks | Repeated forks | Copies | Capacity used | At batch boundary | Failure starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| 78/79 | 2,217,766 | 1,541,608 | 1,377,436 | 1,743,020 | 91.91% | 54,293 | 53,382 |
| 80/81 | 2,210,285 | 1,521,559 | 1,357,765 | 1,724,991 | 91.56% | 54,073 | 53,172 |

| Source counts | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 78/79 Requested | 241,834,518 | 7,367,334 | 3,616,813 | 1,958,943 | 1,149,690 | 717,261 | 448,367 | 1,090,288 |
| 78/79 After path cap | 253,564,344 | 3,241,095 | 682,915 | 403,087 | 154,500 | 59,097 | 24,326 | 53,850 |
| 78/79 Actual | 256,641,606 | 1,397,929 | 110,754 | 19,086 | 7,120 | 3,666 | 1,856 | 1,197 |
| 80/81 Requested | 243,440,294 | 6,765,609 | 3,045,591 | 1,660,014 | 1,004,967 | 668,135 | 469,747 | 1,154,367 |
| 80/81 After path cap | 253,787,712 | 3,063,411 | 670,718 | 403,259 | 150,358 | 57,046 | 27,655 | 48,565 |
| 80/81 Actual | 256,687,165 | 1,376,628 | 111,984 | 19,129 | 6,875 | 3,583 | 1,927 | 1,433 |

| Leaves per start | 1 | 2–4 | 5–8 | 9–16 | 17–31 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| 78/79 | 2,053,594 | 62,028 | 21,484 | 27,268 | 48,940 | 4,452 |
| 80/81 | 2,046,491 | 60,982 | 21,615 | 28,877 | 48,316 | 4,004 |

These are [per-action splits](SCORE.md). Positive-age source counts include the original. A count of one means no split. A repeated fork has a branched parent. Leaves include completed and active continuations at cutoff. The [audit](score_report.py) reconstructs every lane segment and [replays priorities](score_priority.py) from scores saved before assignment. At a batch boundary, no already trained prefix changes. Every new copy replaces a fresh reset and leaves the preceding episode intact.

| Worker pair and outcome | Total | No split | One action | 2–5 | 6–32 | Over 32 | D = 32 | D > 16 | Shared rollout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 78/79 safety | 101,346 | 14,714 | 9,863 | 23,438 | 36,754 | 16,577 | 30,110 | 64,986 | 51,929 |
| 78/79 timeout | 30,329 | 3,677 | 28 | 115 | 799 | 25,710 | 17,631 | 22,418 | 391 |
| 80/81 safety | 100,466 | 14,766 | 10,654 | 22,704 | 34,679 | 17,663 | 30,552 | 65,115 | 49,790 |
| 80/81 timeout | 30,633 | 3,547 | 40 | 85 | 755 | 26,206 | 16,328 | 21,915 | 456 |

| Worker pair and outcome | Failure starts | With a split | Within 32 | Within 5 | Loss mass | Within 5 mass |
|---|---:|---:|---:|---:|---:|---:|
| 78/79 safety | 44,946 | 30,232 | 21,564 | 9,796 | 43353.2 | 5593.6 |
| 78/79 timeout | 11,735 | 8,058 | 167 | 34 | 11045.7 | 28.8 |
| 80/81 safety | 44,182 | 29,416 | 20,503 | 9,510 | 42796.6 | 5213.1 |
| 80/81 timeout | 12,416 | 8,869 | 131 | 29 | 10820.4 | 16.3 |

The [last split](score_distance.py) is measured separately for each failure path, including the terminal action. D is the path multiplier. D above 16 precludes another split. Shared rollout counts terminals for which the last fork and its prefix are in the same PPO rollout as the terminal. The second table counts distinct starts within each outcome. A start can contribute to both outcomes. Loss mass sums the coefficients on failure terminals for one epoch.

| Workers | Direct prefixes | Raw change | Standardized change | Standardized sign flips | Complete split starts | All succeeded | Mixed | All failed | Censored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [78/79](scorePrefix78U1000.json) | 1.266% | 7.278% | 7.221% | 0.092% | 163,556 | 128,668 | 33,044 | 1,844 | 616 |
| [80/81](scorePrefix80U1000.json) | 1.233% | 7.146% | 7.064% | 0.095% | 163,174 | 128,415 | 33,361 | 1,398 | 620 |

The [prefix diagnostic](SCORE.md#what-does-averaging-the-continuations-change) follows only the original lane for the return estimate on the same observations and actions. Direct prefixes are the share of actions with a later fork on that lane in the same rollout before termination. The two changes are coefficient-weighted root mean square differences relative to the original magnitude. Sign flips use the same coefficients. Starts with any unfinished leaf at cutoff are reported as censored and omitted from the three outcome columns.

| Workers | Center shift in SD | Mean absolute shift | SD ratio | RMS change | Sign flips | Flips by weight | Zero on either side | Absolute signal on flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [78/79](advantageScore78U1000.json) | +0.007 | 0.012 | 0.876 | 0.135 | 1.522% | 1.652% | 0.000% | 0.033% |
| [80/81](advantageScore80U1000.json) | +0.007 | 0.012 | 0.868 | 0.142 | 1.553% | 1.690% | 0.000% | 0.036% |

The [normalization diagnostic](SEARCH.md#advantage-normalization-diagnostic) applies the sampling coefficients when centering and scaling the same raw advantages. Each worker rollout is reduced separately. The first two columns after the worker IDs measure the center shift in units of the original SD. RMS is the root mean squared change in standardized advantages under the loss weights. The last column is the share of weighted absolute advantage on actions whose sign would reverse. Training still uses ordinary standardization.

</details>

RJ45 accounts for 125 of the 168 net losses across the two comparisons. The 16 mm peg gained 37, while the other three tasks together lost 80. On RJ45, among trials where both policies succeeded, the split policies needed 0.80 and 1.92 more actions on average. Across all tasks there were 93 additional safety failures and 75 additional pure timeouts. Neither of the two comparisons tells us which change in training caused this gap.

The [host audit](hostWave3.json) binds all four training runs to the same code, matches the two start records and verifies all 20 evaluation files. Each fitted pair used the same physical GPU for both evaluations on each table. The 32,768 new training slots and 32,768 evaluation slots passed exact task-state duplicate checks against each other and 56 earlier tables.

At the same simulator budget, training recorded 262,774 failure terminations against 96,131 with ordinary PPO. Summing within each training pair after collapsing branches to their episode starts gives about 59,245 effective failures across the two split runs. Additional terminations did not predict an improvement in final success. The separately selected lower-capacity proposal has its own held-out comparison.

[Selection lock](choiceScore49.json) and [full replication report](confirmScore49.json) produced with [search_confirm.py](search_confirm.py).

### How much did the two training runs differ?

Each column of success counts uses the same 81,920 trials. The two runs per arm differ in both training random streams and initial-state catalogs. The separately selected run on workers 66/67 uses a different evaluation bank and is excluded here.

| Arm | 78/79 clean | 80/81 clean | Only second | Only first | Both fail | Second minus first, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 81,103 | 81,121 | 648 | 630 | 169 | +0.022 [−0.069, +0.114] |
| Method | 81,048 | 81,008 | 685 | 725 | 187 | −0.049 [−0.145, +0.051] |

The change in the method advantage between these two runs is −0.071 [−0.201, +0.064] percentage points. We computed both paired differences on each trial before drawing slots jointly. These intervals capture uncertainty in evaluation slots, conditional on the trained policies. Two training runs do not establish a general range for variation between seeds.

[Run comparison](confirmScore49Pairs.json) from [training_pairs.py](training_pairs.py). Reproduce after scoring all trials.

    ./pyfast "$a/training_pairs.py" "$root" "$a/confirmScore49.json" > confirmScore49Pairs.json

## Independent replication of adaptive resets

Adaptive resets lost both independent comparisons. The positive screen (+24 on 20,480 trials) did not replicate. Each run used 1,000 updates of 262,144 simulator actions from the same checkpoint at 53,000, with the original reward and zero entropy bonus. The sampling rule uses past outcomes for each initial slot and keeps half of the ordinary reset distribution.

![Comparison with the matched ordinary policy](confirmHistory45.png)

[中文图表](confirmHistory45CN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 80,822 | 98.660% | 873 | 225 | 67,565 | 80,790 |
| 74/75 Ordinary, entropy zero | 81,088 | 98.984% | 602 | 230 | 71,786 | 81,079 |
| 74/75 Adaptive resets | 81,001 | 98.878% | 662 | 257 | 71,476 | 80,972 |
| 76/77 Ordinary, entropy zero | 81,087 | 98.983% | 587 | 246 | 71,172 | 81,063 |
| 76/77 Adaptive resets | 81,033 | 98.917% | 658 | 229 | 71,595 | 81,003 |

The early columns count clean completions by actions 100 and 350 on the same evaluation trajectories. The primary endpoint is action 375, or 15 seconds. Safety takes precedence over simultaneous timeout and assembly.

| Contrast | Change in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | -0.106 [-0.201, -0.011] | -0.293 | -0.116 | -0.067 | -0.043 | -0.012 |
| Pair 2 | -0.066 [-0.161, +0.032] | -0.012 | +0.128 | -0.037 | -0.085 | -0.323 |
| Equal average | -0.086 [-0.155, -0.016] | -0.153 | +0.006 | -0.052 | -0.064 | -0.168 |
| Method vs 53,000 | +0.238 [+0.146, +0.327] | -0.195 | +0.128 | +0.061 | +0.098 | +1.099 |
| Ordinary vs 53,000 | +0.324 [+0.233, +0.413] | -0.043 | +0.122 | +0.113 | +0.162 | +1.266 |

The first two rows subtract ordinary from the selected method within each training pair. The third row averages them equally. Task columns show changes in percentage points. Average comparisons to the unmodified policy use those same four new tables.

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Pair 1 | -0.012 [-0.302, +0.277] | -0.130 [-0.223, -0.034] |
| Pair 2 | -0.323 [-0.601, -0.043] | -0.002 [-0.098, +0.096] |
| Equal average | -0.168 [-0.368, +0.032] | -0.066 [-0.134, +0.001] |
| Method vs 53,000 | +1.099 [+0.798, +1.406] | +0.023 [-0.062, +0.103] |
| Ordinary vs 53,000 | +1.266 [+0.964, +1.565] | +0.089 [+0.004, +0.170] |

These are descriptive contrasts. The second column pools trials of the connector task and the third averages the other four tasks equally in every resample. The primary metric uses all five tasks.

| Table | Pair 1 won | Lost | Net | Pair 2 won | Lost | Net | Mean pp omitting table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2452000 | 150 | 197 | -47 | 159 | 165 | -6 | -0.072 |
| 2452100 | 170 | 181 | -11 | 176 | 166 | 10 | -0.114 |
| 2452200 | 149 | 181 | -32 | 168 | 180 | -12 | -0.079 |
| 2452300 | 173 | 170 | 3 | 162 | 208 | -46 | -0.080 |

Removing one table at a time is descriptive. The registered decision uses all four tables and both pairs. The 95% paired intervals resample starting slots within table and task and exclude variation across training runs.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 74/75 Ordinary, entropy zero | 49,802 | 39,476 | 10,326 | 49,802 | 49,802 | 0.3015 | 13.553% |
| 74/75 Adaptive resets | 81,491 | 65,155 | 16,336 | 81,491 | 58,745 | 0.2995 | 13.171% |
| 76/77 Ordinary, entropy zero | 49,894 | 38,967 | 10,927 | 49,894 | 49,894 | 0.3044 | 13.484% |
| 76/77 Adaptive resets | 67,191 | 52,819 | 14,372 | 67,191 | 55,224 | 0.2992 | 13.644% |

Training failures count terminal transitions. Failure roots count separate episode starts with at least one failure. Root ESS is the Kish effective sample size after adding the normalized loss coefficients of failures that share an episode start. It measures weight concentration. It cannot establish the independence or quality of the updates. Arm SD is the average of the seven final action standard deviations. Above 0.9 counts the fraction of training actions exceeding at least one arm limit used at evaluation. The training commands were uncapped.

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair 1 | 92 | 90 | 373 | 437 | 177 | 202 | 6 | 4 | -87 | 0.45 |
| Pair 2 | 111 | 90 | 367 | 456 | 187 | 173 | 3 | 6 | -54 | −0.63 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](confirmHistory45Outcomes.json) come from [search_outcomes.py](search_outcomes.py).

<details>

<summary>Action limits and learning diagnostics</summary>

| Workers and arm | Raw failure ESS | Loss ESS | Safety loss ESS | Later safety loss ESS | Timeout loss ESS |
|---|---:|---:|---:|---:|---:|
| 74/75 Ordinary | 49,802 | 49,802 | 39,476 | 32,671 | 10,326 |
| 74/75 Adaptive resets | 58,797 | 58,745 | 44,430 | 35,967 | 14,330 |
| 76/77 Ordinary | 49,894 | 49,894 | 38,967 | 31,703 | 10,927 |
| 76/77 Adaptive resets | 55,253 | 55,224 | 42,215 | 34,307 | 13,030 |

Raw uses the initial importance ratio at the time the reset was issued. Loss uses the coefficient after normalization over the worker rollout. Later safety failures occur after action five. There are no branches in these arms.

| Workers | Candidate | Starts | Failures | Failure ESS | Safety ESS after five | Timeout ESS | Failures on flagged slots |
|---|---:|---:|---:|---:|---:|---:|---:|
| [74/75](historyReplay74.json) | Actual | 4,562,245 | 80,794 | 58,409 | 35,679 | 14,337 | 14,412 |
| [74/75](historyReplay74.json) | Uniform replay | 4,491,890 | 48,222 | 48,222 | 31,191 | 11,503 | 1,986 |
| [74/75](historyReplay74.json) | With success factor | 4,568,284 | 64,720 | 56,962 | 35,297 | 13,621 | 4,480 |
| [74/75](historyReplay74.json) | Actual with PPO scaling | 4,562,245 | 80,794 | 58,357 | 35,651 | 14,330 | 14,412 |
| [76/77](historyReplay76.json) | Actual | 4,556,428 | 66,707 | 54,905 | 34,042 | 13,037 | 2,560 |
| [76/77](historyReplay76.json) | Uniform replay | 4,502,971 | 46,429 | 46,429 | 30,358 | 10,627 | 509 |
| [76/77](historyReplay76.json) | With success factor | 4,566,178 | 60,989 | 53,956 | 33,789 | 12,479 | 954 |
| [76/77](historyReplay76.json) | Actual with PPO scaling | 4,556,428 | 66,707 | 54,876 | 34,030 | 13,030 | 2,560 |

The [equal-cost replay](HISTORY.md#equal-cost-replay-of-the-online-run) restricts all rows to starts that could run for 350 actions. The uniform and success-factor rows are projections, rounded to whole counts, holding the observed outcomes fixed. The success factor discounts states with a low estimated chance of success. A flagged slot had at least 32 previous observations and no successes in the available history when sampled. Flags have no effect on inclusion.

| Workers | Proposal | Raw | Raw, scaled | Standardized | Standardized, scaled |
|---|---:|---:|---:|---:|---:|
| [74/75](slotAdvantage74.json) | Uniform | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| [74/75](slotAdvantage74.json) | Failure score | 1.0014 | 0.9725 | 1.0016 | 0.9716 |
| [74/75](slotAdvantage74.json) | Advantage score | 0.9439 | 0.9516 | 0.9417 | 0.9499 |
| [74/75](slotAdvantage74.json) | Recorded PPO | — | 0.9724 | — | 0.9714 |
| [76/77](slotAdvantage76.json) | Uniform | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| [76/77](slotAdvantage76.json) | Failure score | 0.9934 | 0.9714 | 0.9932 | 0.9705 |
| [76/77](slotAdvantage76.json) | Advantage score | 0.9453 | 0.9524 | 0.9434 | 0.9508 |
| [76/77](slotAdvantage76.json) | Recorded PPO | — | 0.9713 | — | 0.9704 |

The [advantage comparison](HISTORY.md#does-the-failure-proposal-also-reduce-the-second-moment-of-the-advantage) gives second moments of the weighted advantages relative to uniform. Scaled projections divide by the squared mean weight per action in each time stratum. The recorded PPO row uses the actual per-rollout scaling. Only the failure score was used in training. The comparison omits gradients, clipping and feedback.

| Workers | Task | Median correlation | Clean | Failed | Weighted failure rate |
|---|---:|---:|---:|---:|---:|
| 74/75 | Large gear | 0.647 | 112,270 | 15,704 | 7.203% |
| 74/75 | 16 mm peg | 0.574 | 103,923 | 6,557 | 3.053% |
| 74/75 | 12 mm peg | 0.596 | 108,401 | 5,357 | 3.109% |
| 74/75 | 8 mm rod | 0.394 | 109,365 | 5,163 | 3.010% |
| 74/75 | RJ45 | 0.526 | 98,143 | 13,250 | 5.776% |
| 76/77 | Large gear | 0.784 | 120,479 | 12,671 | 6.476% |
| 76/77 | 16 mm peg | 0.632 | 108,578 | 3,900 | 2.464% |
| 76/77 | 12 mm peg | 0.613 | 108,879 | 4,304 | 2.724% |
| 76/77 | 8 mm rod | 0.647 | 113,124 | 5,450 | 2.954% |
| 76/77 | RJ45 | 0.487 | 100,553 | 9,618 | 5.770% |

Correlation measures the relation between raw advantage scores and smoothed failure rates over slots in the same task. Counts use the top tenth of the latest available ranking on each worker, omitting the initial period without a ranking. The last column uses the original issue weights.

| Workers | Center shift in SD | Mean absolute shift | SD ratio | RMS change | Sign flips | Flips by weight | Zero on either side | Absolute signal on flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [74/75](advantageHistory74U1000.json) | +0.005 | 0.005 | 0.948 | 0.055 | 0.687% | 0.696% | 0.000% | 0.005% |
| [76/77](advantageHistory76U1000.json) | +0.005 | 0.005 | 0.946 | 0.059 | 0.618% | 0.627% | 0.000% | 0.004% |

The [normalization diagnostic](SEARCH.md#advantage-normalization-diagnostic) applies the sampling coefficients when centering and scaling the same raw advantages. Each worker rollout is reduced separately. The first two columns after the worker IDs measure the center shift in units of the original SD. RMS is the root mean squared change in standardized advantages under the loss weights. The last column is the share of weighted absolute advantage on actions whose sign would reverse. Training still uses ordinary standardization.

</details>

The matched shortfalls were 87 and 54 successes in 81,920 trials per pair. The mean difference was −0.086 percentage points with a 95% paired interval of [−0.155, −0.016]. Removing any one evaluation table kept the sign negative. Across both pairs, transitions between success and safety failures after action five cost 153 net successes. Early safety transitions gained 23 and pure timeouts cost 11. The RJ45 shortfall was concentrated in the second pair.

The [host audit](hostWave2.json) binds all four training runs to the same code, matches the two start records and verifies all 20 evaluation files. Each fitted pair used the same physical GPU for both evaluations on each table. The 32,768 new training slots and 32,768 evaluation slots passed exact task-state duplicate checks against each other and 72 earlier tables.

Both runs raised the effective count of weighted failure examples by episode start (about 18% and 11%). Neither gain predicted the sign of the change in success. We retain these measurements as diagnostics and keep five-task success as the decision criterion.

### RJ45 shares of sampled actions and loss terms

These are shares of actions and loss diagnostics on the two adaptive runs. The residual is the difference between the initial value estimate and the return target. The last two columns apply the PPO sampling coefficients to the squared residual and absolute standardized advantage. They describe quantities before the minibatch updates. Actual clipped gradients can differ.

| Worker seeds | Actions | Loss coefficient | Weighted squared residual | Weighted absolute advantage |
|---|---:|---:|---:|---:|
| [74/75](exposureHistory74U1000.json) | 29.70% | 29.58% | 34.60% | 33.95% |
| [76/77](exposureHistory76U1000.json) | 30.14% | 29.84% | 35.78% | 34.41% |

[Selection lock](choiceHistory45.json) and [full replication report](confirmHistory45.json) produced with [search_confirm.py](search_confirm.py).

### How much did the two training runs differ?

Each column of success counts uses the same 81,920 trials. The two runs per arm differ in both training random streams and initial-state catalogs. The separately selected run on workers 66/67 uses a different evaluation bank and is excluded here.

| Arm | 74/75 clean | 76/77 clean | Only second | Only first | Both fail | Second minus first, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 81,088 | 81,087 | 649 | 650 | 183 | −0.001 [−0.096, +0.094] |
| Method | 81,001 | 81,033 | 759 | 727 | 160 | +0.039 [−0.065, +0.142] |

The change in the method advantage between these two runs is +0.040 [−0.094, +0.173] percentage points. We computed both paired differences on each trial before drawing slots jointly. These intervals capture uncertainty in evaluation slots, conditional on the trained policies. Two training runs do not establish a general range for variation between seeds.

[Run comparison](confirmHistory45Pairs.json) from [training_pairs.py](training_pairs.py). Reproduce after scoring all trials.

    ./pyfast "$a/training_pairs.py" "$root" "$a/confirmHistory45.json" > confirmHistory45Pairs.json

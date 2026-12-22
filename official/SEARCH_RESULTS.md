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

# A cost of one for every failed assembly

**With a terminal failure cost and γ = 1, the combined policy reached 85.21% versus 80.50% for ordinary training after 1,000 updates. It lost less of the 98.68% starting performance. Under the original reward the same sampling comparison was 98.12% versus 98.59%.**

## Matched evaluation

Ordinary training samples uniformly within each task. Combined training also uses risk-based resets, recursive safety splits and weighted loss. The comparison uses the first 1,000 updates of each continuation from the same five-task policy. The original combined run also continued past this point. The two original runs use [the previous reward configuration](REWARD.md). The two failure-cost runs use a single terminal cost, with the changes described in [training design](#training-design).

All five models use the same 20,480 initial conditions and sampling seeds. Each task has 4,096 trials, and the mean gives every task equal weight. Evaluation caps actions at factor 0.9 and stops at the first terminal event or 15 seconds. Safety failures take precedence when two flags coincide. All training and evaluation checks found zero solver faults.

| Policy | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 | Clean | Mean | Safety | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Start at 53,000 | 98.78% | 99.05% | 99.39% | 99.39% | 96.78% | 20,209 | 98.677% | 206 | 65 |
| Original, ordinary | 98.14% | 99.07% | 99.49% | 99.37% | 96.88% | 20,191 | 98.589% | 247 | 42 |
| Original, combined | 98.17% | 98.90% | 99.22% | 99.34% | 94.95% | 20,094 | 98.115% | 330 | 56 |
| Failure cost, ordinary | 94.38% | 87.96% | 80.00% | 93.16% | 46.97% | 16,486 | 80.498% | 1,182 | 2,812 |
| Failure cost, combined | 96.90% | 92.53% | 88.87% | 97.19% | 50.56% | 17,451 | 85.210% | 978 | 2,051 |

Changes subtract the second model from the first. Gained and lost count switches in clean success on matched trials. Intervals in percentage points use 5,000 paired bootstrap resamples of visited initial slots within tasks. Positive failure changes mean more failures. The intervals condition on one training trajectory per arm and do not capture training variation.

| Comparison | Gained | Lost | Success, pp | Safety failure, pp | Timeout, pp |
|---|---:|---:|---:|---:|---:|
| Failure cost, combined vs Failure cost, ordinary | 2,319 | 1,354 | +4.712 [+4.118, +5.324] | −0.996 [−1.407, −0.588] | −3.716 [−4.292, −3.151] |
| Original, combined vs Original, ordinary | 243 | 340 | −0.474 [−0.718, −0.233] | +0.405 [+0.184, +0.624] | +0.068 [−0.023, +0.162] |
| Failure cost, ordinary vs Original, ordinary | 173 | 3,878 | −18.091 [−18.711, −17.477] | +4.565 [+4.217, +4.931] | +13.525 [+12.994, +14.041] |
| Failure cost, combined vs Original, combined | 209 | 2,852 | −12.905 [−13.443, −12.364] | +3.164 [+2.839, +3.491] | +9.741 [+9.289, +10.195] |
| Failure cost, ordinary vs Start at 53,000 | 137 | 3,860 | −18.179 [−18.804, −17.555] | +4.766 [+4.427, +5.119] | +13.413 [+12.874, +13.937] |
| Failure cost, combined vs Start at 53,000 | 158 | 2,916 | −13.467 [−14.020, −12.923] | +3.770 [+3.453, +4.096] | +9.697 [+9.253, +10.157] |

The combined-minus-ordinary gap changed by **+5.186 [+4.536, +5.852] percentage points** between the new and original settings. This contrast pairs all four outcomes before resampling. It measures how the gap changed on this bank. It does not isolate the sign of the reward, any single sampling component or a training-seed effect.

### What happened under the failure cost?

| Task | Ordinary safety | Ordinary timeout | Combined safety | Combined timeout | Combined success change, pp |
|---|---:|---:|---:|---:|---:|
| Large gear | 205 | 25 | 124 | 3 | +2.515 [+1.649, +3.385] |
| 16 mm peg | 65 | 428 | 47 | 259 | +4.565 [+3.332, +5.825] |
| 12 mm peg | 99 | 720 | 75 | 381 | +8.862 [+7.359, +10.358] |
| 8 mm rod | 55 | 225 | 48 | 67 | +4.028 [+3.031, +5.025] |
| RJ45 | 758 | 1,414 | 684 | 1,341 | +3.589 [+1.740, +5.467] |

The combined policy had 965 more clean finishes across the five tasks. There were 761 fewer pure timeouts and 204 fewer safety failures. The largest gain was on the 12 mm peg, with 363 additional clean finishes. RJ45 still failed on almost half the trials. Scoring through 14 seconds actually widens the combined advantage to 5.08 points. The last second contributes 219 successes to the combined policy and 295 to ordinary.

### Would the last second explain the difference?

Columns through 15 seconds give cumulative clean completions on the same capped trajectories. The last-second column counts successes on actions 351–375. Training uses 350 actions without that cap. Scoring the validation trials at action 350 checks the time limit in isolation. It does not change the trained policy or recreate the training distribution.

| Policy | By 4 s | By 8 s | By 14 s | By 15 s | Last second | Mean actions | RJ45 mean actions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start at 53,000 | 16,917 | 19,927 | 20,205 | 20,209 | 4 | 62.72 | 93.90 |
| Original, ordinary | 17,175 | 19,953 | 20,185 | 20,191 | 6 | 60.42 | 91.56 |
| Original, combined | 16,673 | 19,741 | 20,084 | 20,094 | 10 | 63.04 | 97.66 |
| Failure cost, ordinary | 7,367 | 12,840 | 16,191 | 16,486 | 295 | 122.26 | 142.37 |
| Failure cost, combined | 8,138 | 14,582 | 17,232 | 17,451 | 219 | 112.43 | 137.33 |

Durations above include only successful trials under each policy. Below, action changes use trials where both policies succeeded cleanly at 15 seconds. Positive means slower. Each action takes 0.04 seconds.

| Comparison | Success by 14 s, pp | Both clean | Mean action change | RJ45 both clean | RJ45 change |
|---|---:|---:|---:|---:|---:|
| Failure cost, combined vs Failure cost, ordinary | +5.083 [+4.472, +5.710] | 15,132 | −13.72 | 1,270 | −9.15 |
| Failure cost, ordinary vs Original, ordinary | −19.502 [−20.128, −18.878] | 16,313 | 70.27 | 1,871 | 72.72 |
| Failure cost, combined vs Original, combined | −13.926 [−14.480, −13.376] | 17,242 | 56.67 | 1,999 | 61.01 |

## Training outcomes

These counts use equal budgets of 262,144,000 actions per arm. Raw failures comprise safety events and pure timeouts. The simultaneous column counts trials where both safety and assembly flags fired, already included under safety. In both new runs, the number of environment rewards equal to −1 matches the all-failure column exactly. Each of those transitions reached PPO once in each of five passes.

| Training run | Completions | Safety failures | Timeouts | All failures | Simultaneous | Safety / 10k | Timeout / 10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, ordinary | 4,363,884 | 67,669 | 9,735 | 77,404 | 356 | 2.581 | 0.371 |
| Original, combined | 3,856,804 | 146,273 | 17,741 | 164,014 | 313 | 5.580 | 0.677 |
| Failure cost, ordinary | 2,639,730 | 81,993 | 105,619 | 187,612 | 162 | 3.128 | 4.029 |
| Failure cost, combined | 2,552,050 | 105,441 | 98,265 | 203,706 | 101 | 4.022 | 3.749 |

Combined training collected 13,759 failures versus 6,167 in the first 100 updates. In the last 100 the counts were 32,128 versus 32,818. Across all 1,000 updates it collected 8.6% more failed terminals. After rollout normalization those terminals carried a total PPO coefficient of 160,504 per pass, below the ordinary total of 187,612. Neither count measures the gradient because the advantages and policy derivatives vary.

Each cell below shows completions / safety failures / timeouts for the preceding 100 updates, or 26,214,400 actions. A completion includes a success or any valid failure. A copy that replaces an interrupted lane is not counted as an environment termination at replacement.

| Updates | Original, ordinary | Original, combined | Failure cost, ordinary | Failure cost, combined |
|---|---:|---:|---:|---:|
| 100 | 422,310 / 6,542 / 1,157 | 382,308 / 14,801 / 1,677 | 391,003 / 4,643 / 1,524 | 357,478 / 11,606 / 2,153 |
| 200 | 430,383 / 6,668 / 1,050 | 386,449 / 14,733 / 1,860 | 352,057 / 4,610 / 2,458 | 327,231 / 9,470 / 2,795 |
| 300 | 432,357 / 6,759 / 1,025 | 387,447 / 14,748 / 1,597 | 316,519 / 5,495 / 4,212 | 292,622 / 8,751 / 4,582 |
| 400 | 433,799 / 6,881 / 990 | 388,124 / 15,154 / 1,773 | 278,258 / 6,978 / 7,098 | 265,747 / 8,578 / 7,297 |
| 500 | 436,150 / 6,811 / 948 | 384,196 / 14,898 / 1,784 | 254,665 / 7,486 / 9,107 | 252,846 / 9,261 / 8,113 |
| 600 | 438,566 / 6,782 / 909 | 386,868 / 14,619 / 1,672 | 235,942 / 8,601 / 11,570 | 235,281 / 10,085 / 10,078 |
| 700 | 440,793 / 7,035 / 893 | 387,356 / 14,566 / 1,738 | 222,836 / 9,840 / 13,958 | 221,168 / 10,995 / 12,590 |
| 800 | 440,403 / 6,716 / 991 | 384,766 / 14,392 / 1,932 | 208,237 / 10,613 / 16,786 | 210,716 / 12,069 / 14,239 |
| 900 | 443,979 / 6,867 / 890 | 383,187 / 14,056 / 1,861 | 196,898 / 11,727 / 18,088 | 201,744 / 12,396 / 16,520 |
| 1,000 | 445,144 / 6,608 / 882 | 386,103 / 14,306 / 1,847 | 183,315 / 12,000 / 20,818 | 187,217 / 12,230 / 19,898 |

### Which safety failures reached PPO?

The new combined run made 991,702 extra copies in 445,736 split events, including 266,249 events on already split trajectories. It interrupted 744,819 within-rollout continuations. Grouping safety terminals by original reset removes repeated credits for descendants of the same start. Several independent resets can draw the same catalog slot.

| Training run | Safety terminals | Resets | Initial slots | Coefficient sum | ESS by reset | ESS by slot |
|---|---:|---:|---:|---:|---:|---:|
| Original, ordinary | 67,669 | 67,669 | 11,344 | 67,669 | 67,669 | 2,800 |
| Original, combined | 146,273 | 99,791 | 10,249 | 87,334 | 44,666 | 3,648 |
| Failure cost, ordinary | 81,993 | 81,993 | 11,147 | 81,993 | 81,993 | 4,204 |
| Failure cost, combined | 105,441 | 71,615 | 8,253 | 73,737 | 35,887 | 3,506 |

Coefficient sums are per pass after rollout normalization on each worker. The effective sample size (ESS) is the squared sum of coefficients divided by the sum of squared group coefficients. It describes concentration at a chosen grouping level. Shared histories, repeated states and PPO advantages prevent reading it as a count of independent gradients.

## Action distribution

The actor samples a diagonal Gaussian. Standard deviations (SD) are learned in normalized action units. The arm column averages seven dimensions, and the gripper has its own dimension. Entropy is the sum of the eight marginal differential entropies in nats. The last columns use the actual first episodes in validation and count an action once if any arm component exceeds the execution cap.

| Policy | Mean arm SD | Gripper SD | Entropy | Recorded actions | Clipped arm actions | Clip share |
|---|---:|---:|---:|---:|---:|---:|
| Start at 53,000 | 0.5159 | 1.5736 | 5.972 | 1,302,411 | 122,324 | 9.39% |
| Original, ordinary | 0.5474 | 1.5218 | 6.265 | 1,247,790 | 136,668 | 10.95% |
| Original, combined | 0.5863 | 1.6118 | 6.889 | 1,307,980 | 136,693 | 10.45% |
| Failure cost, ordinary | 1.1193 | 2.7044 | 12.448 | 3,262,393 | 39,238 | 1.20% |
| Failure cost, combined | 0.9938 | 2.2667 | 11.481 | 2,889,277 | 37,205 | 1.29% |

Both failure-cost runs learned larger noise scales than their original counterparts. At every 200-update reading, the combined run had lower arm and gripper deviations than the failure-cost ordinary run. Yet only 1.29% of combined and 1.20% of ordinary validation actions exceeded the cap. On fixed observations, replacing only the original deviations raises the clipping probability, while replacing the means moves it down sharply. The two changes occur together in the trained policies.

### Fixed observations

For each mode and update, evaluate the matched pair of policies on the same 9,600 archived intermediate frames from uniform source selection under the starting policy. For each arm joint, compute the Gaussian mass inside its execution limits. The chance of clipping at least one joint is one minus the product of those seven probabilities. Average over frames. The four percentage columns combine old and new means and noise scales at the same update. The two gripper columns give the probability of sampling the opposite sign from the predicted mean.

| Mode | Updates | New arm SD | Old | New SD only | New mean only | New | Old grip sign flips | New grip sign flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ordinary | 200 | 0.6331 | 9.10% | 10.42% | 3.21% | 3.99% | 6.77% | 6.88% |
| ordinary | 400 | 0.7659 | 8.92% | 12.51% | 1.88% | 3.21% | 6.66% | 7.85% |
| ordinary | 600 | 0.8901 | 9.23% | 15.16% | 0.56% | 1.91% | 6.42% | 7.80% |
| ordinary | 800 | 1.0026 | 9.23% | 16.85% | 0.45% | 1.82% | 6.55% | 8.23% |
| ordinary | 1,000 | 1.1193 | 9.15% | 18.31% | 0.44% | 2.13% | 6.27% | 8.69% |
| combined | 200 | 0.6084 | 8.31% | 9.24% | 3.09% | 3.66% | 6.90% | 7.95% |
| combined | 400 | 0.7054 | 9.46% | 11.98% | 0.77% | 1.43% | 6.94% | 7.94% |
| combined | 600 | 0.8080 | 9.07% | 13.55% | 0.93% | 2.05% | 6.92% | 7.46% |
| combined | 800 | 0.8996 | 9.11% | 15.58% | 1.38% | 2.96% | 7.04% | 7.66% |
| combined | 1,000 | 0.9938 | 9.36% | 17.83% | 0.49% | 1.95% | 6.81% | 7.20% |

These are analytical probabilities for archived observations, distinct from the measured validation frequencies. No simulation actions were executed in this check. It cannot identify the effect of changing the entropy coefficient or predict closed-loop success after replacing a noise scale.

## Did the critic predict the observed failures?

At reset the combined critic estimated 15.98% failure, close to the 15.86% observed by 14 seconds. Among episodes still active after 320 actions, it estimated 41.15% versus 90.23% observed. The ordinary critic showed a similar late shortfall. Both still ranked failures well at that point. Even within task and at nearly equal scores, the observed risk was much higher late in an episode.

The failure cost implies a value target of minus the failure probability for the training policy at a specified state and remaining time. For each held-out trial, the [value probe](value_probe.py) temporarily copied selected observations before sampling actions. After the trial batch ended, it evaluated the saved critic on CPU and retained only its scalar predictions. The probe never selects actions and the observations never enter training. Both saved models use five frames of relative pose, velocity, joint position and previous action, together with the current point cloud. Their inputs have no explicit clock. The observed state can give indirect clues about time left.

Both outcomes below use the same capped validation trajectories. A failure by a deadline means no clean finish by that deadline, including any earlier safety failure. The 14-second column matches the training deadline. Both columns still differ from training in their action cap, catalog and state distribution. This comparison cannot isolate the effect of the cap or measure value error on the actual training batches.

Each row pools the trials still active after the indicated number of actions. Later rows change the task mix and exclude earlier endings. AUC measures how often −V ranks a failed trial above a successful one, giving ties half credit. It is possible to rank failures well and still miss their frequency.

| Run | Actions elapsed | Still active | Mean −V | Failed at 14 s | Failed at 15 s | AUC 14 s | AUC 15 s | Skill 14 s | Outside 0–1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 0 | 20,480 | 18.31% | 20.94% | 19.50% | 0.870 | 0.871 | 0.321 | 1,613 |
| Ordinary | 32 | 15,873 | 21.84% | 25.77% | 23.91% | 0.855 | 0.858 | 0.310 | 90 |
| Ordinary | 64 | 14,469 | 22.79% | 27.71% | 25.68% | 0.852 | 0.855 | 0.305 | 145 |
| Ordinary | 128 | 11,122 | 25.04% | 34.36% | 31.70% | 0.845 | 0.847 | 0.277 | 87 |
| Ordinary | 256 | 4,948 | 35.00% | 68.29% | 62.33% | 0.843 | 0.832 | −0.269 | 14 |
| Ordinary | 320 | 3,622 | 38.51% | 89.01% | 80.87% | 0.901 | 0.857 | −2.734 | 10 |
| Combined | 0 | 20,480 | 15.98% | 15.86% | 14.79% | 0.890 | 0.891 | 0.366 | 1,619 |
| Combined | 32 | 15,911 | 19.04% | 19.69% | 18.31% | 0.879 | 0.881 | 0.367 | 166 |
| Combined | 64 | 14,324 | 19.80% | 21.32% | 19.79% | 0.883 | 0.886 | 0.374 | 255 |
| Combined | 128 | 9,781 | 22.98% | 29.07% | 26.83% | 0.879 | 0.881 | 0.367 | 293 |
| Combined | 256 | 3,603 | 36.85% | 68.53% | 62.45% | 0.859 | 0.843 | −0.158 | 59 |
| Combined | 320 | 2,619 | 41.15% | 90.23% | 81.86% | 0.927 | 0.872 | −2.733 | 19 |

The table uses unmodified predictions for the mean and ranking. The final column counts estimates below zero or above one. Skill is one minus the ratio of two mean squared errors for failure at 14 seconds. The numerator clips −V to [0, 1] and the denominator predicts the observed failure frequency for that row. Negative skill means the clipped predictions have higher squared error than the constant estimate.

### At reset by task

| Run | Task at reset | Mean −V | Failed at 14 s | Failed at 15 s | AUC 14 s | AUC 15 s | Last-second successes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | Large gear | 5.25% | 5.71% | 5.62% | 0.752 | 0.750 | 4 |
| Ordinary | 16 mm peg | 10.52% | 13.84% | 12.04% | 0.782 | 0.779 | 74 |
| Ordinary | 12 mm peg | 14.81% | 22.02% | 20.00% | 0.752 | 0.748 | 83 |
| Ordinary | 8 mm rod | 4.79% | 8.11% | 6.84% | 0.794 | 0.794 | 52 |
| Ordinary | RJ45 | 56.17% | 55.03% | 53.03% | 0.769 | 0.766 | 82 |
| Combined | Large gear | 3.40% | 3.10% | 3.10% | 0.712 | 0.712 | 0 |
| Combined | 16 mm peg | 10.07% | 8.64% | 7.47% | 0.737 | 0.739 | 48 |
| Combined | 12 mm peg | 13.50% | 12.79% | 11.13% | 0.739 | 0.741 | 68 |
| Combined | 8 mm rod | 3.54% | 3.32% | 2.81% | 0.728 | 0.726 | 21 |
| Combined | RJ45 | 49.37% | 51.44% | 49.44% | 0.769 | 0.759 | 82 |

### After 320 actions by task

These rows have 30 actions left under the training deadline and 55 under evaluation. The counts differ substantially across tasks. Comparisons within a task still condition on having lasted this long.

| Run | Task | Still active | Mean −V | Failed at 14 s | Failed at 15 s | AUC 14 s | AUC 15 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | Large gear | 35 | 6.99% | 82.86% | 71.43% | 1.000 | 0.992 |
| Ordinary | 16 mm peg | 607 | 15.32% | 83.36% | 71.17% | 0.852 | 0.808 |
| Ordinary | 12 mm peg | 926 | 22.14% | 87.90% | 78.94% | 0.853 | 0.793 |
| Ordinary | 8 mm rod | 363 | 7.43% | 76.86% | 62.53% | 0.890 | 0.833 |
| Ordinary | RJ45 | 1,691 | 63.13% | 94.38% | 89.53% | 0.975 | 0.950 |
| Combined | Large gear | 3 | 3.72% | 100.00% | 100.00% | — | — |
| Combined | 16 mm peg | 380 | 15.19% | 81.32% | 68.68% | 0.860 | 0.817 |
| Combined | 12 mm peg | 529 | 19.66% | 86.01% | 73.16% | 0.828 | 0.802 |
| Combined | 8 mm rod | 116 | 4.30% | 77.59% | 59.48% | 0.915 | 0.864 |
| Combined | RJ45 | 1,591 | 57.25% | 94.66% | 89.50% | 0.982 | 0.913 |

### At reset from lower to higher predicted risk

Rank all resets separately for each policy. Form ten equal groups where possible without separating tied estimates. Group membership can differ across policies. The final column counts trials completing cleanly on actions 351–375.

| Run | Group | Trials | Mean −V | Failed at 14 s | Failed at 15 s | Last-second successes |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 1 | 2,048 | −0.29% | 0.00% | 0.00% | 0 |
| Ordinary | 2 | 2,048 | 1.06% | 0.98% | 0.93% | 1 |
| Ordinary | 3 | 2,048 | 3.43% | 3.08% | 2.73% | 7 |
| Ordinary | 4 | 2,048 | 4.96% | 4.15% | 3.86% | 6 |
| Ordinary | 5 | 2,048 | 7.14% | 9.57% | 8.25% | 27 |
| Ordinary | 6 | 2,048 | 10.03% | 15.48% | 13.77% | 35 |
| Ordinary | 7 | 2,048 | 13.42% | 19.48% | 17.33% | 44 |
| Ordinary | 8 | 2,048 | 19.83% | 29.93% | 26.71% | 66 |
| Ordinary | 9 | 2,048 | 49.27% | 53.91% | 50.59% | 68 |
| Ordinary | 10 | 2,048 | 74.22% | 72.85% | 70.85% | 41 |
| Combined | 1 | 2,048 | −0.29% | 0.29% | 0.29% | 0 |
| Combined | 2 | 2,048 | 0.78% | 0.54% | 0.49% | 1 |
| Combined | 3 | 2,048 | 2.24% | 1.61% | 1.56% | 1 |
| Combined | 4 | 2,048 | 3.65% | 2.78% | 2.49% | 6 |
| Combined | 5 | 2,049 | 5.80% | 4.54% | 4.15% | 8 |
| Combined | 6 | 2,047 | 8.86% | 8.30% | 6.89% | 29 |
| Combined | 7 | 2,048 | 11.91% | 11.57% | 10.45% | 23 |
| Combined | 8 | 2,048 | 17.80% | 15.53% | 13.43% | 43 |
| Combined | 9 | 2,048 | 43.27% | 43.80% | 41.26% | 52 |
| Combined | 10 | 2,048 | 65.75% | 69.63% | 66.89% | 56 |

### Does the same score mean the same risk late in an episode?

For each trial still active after 320 actions, find earlier observations of the same task with −V within 0.01. Exclude all observations from the same initial slot, including the trial itself. Average the outcomes of eligible matches for that trial, then give every matched late trial equal weight. The same earlier observation may contribute to many matches. Fractions in the third column give matched late trials over all late trials. Both differences are late minus early, in percentage points.

| Run | Earlier action | Matched | Early −V | Late −V | Early failure at 14 s | Late failure at 14 s | Δ 14 s | Δ 15 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 32 | 3,508 / 3,622 | 39.07% | 39.06% | 44.16% | 90.34% | +46.18 | +40.75 |
| Ordinary | 128 | 3,615 / 3,622 | 38.50% | 38.51% | 49.06% | 88.99% | +39.93 | +34.78 |
| Ordinary | 256 | 3,611 / 3,622 | 38.52% | 38.52% | 71.68% | 88.98% | +17.30 | +14.85 |
| Combined | 32 | 2,552 / 2,619 | 41.64% | 41.64% | 44.47% | 91.54% | +47.06 | +40.82 |
| Combined | 128 | 2,606 / 2,619 | 41.03% | 41.04% | 50.29% | 90.18% | +39.89 | +34.47 |
| Combined | 256 | 2,614 / 2,619 | 41.12% | 41.13% | 73.06% | 90.21% | +17.15 | +14.60 |

The comparison of 32 with 320 actions also uses half and two-and-a-half times the score tolerance. For ordinary training, the late minus early failure difference at 14 seconds ranges from +46.18 to +46.40 points. For combined training, the late minus early failure difference at 14 seconds ranges from +46.47 to +47.62 points.

This exploratory [matching check](value_age.py) holds task and approximate score fixed. It does not hold the full state fixed. The result cannot show whether adding a clock to the critic would change the trained policy. The [full breakdown](valueAge.json) includes all three tolerances, task counts and reference reuse.

## Training design

Each continuation begins at [model 53,000](README.md#training-cost-through-model-53000), uses two workers with seeds 66 and 67, and collects 32 actions from each of 8,192 environments before each update. There are five passes with four minibatches per pass. Each 1,000-update arm gets 262,144,000 simulator steps. A short frozen tail closes in-flight episodes for verification. All cited training counts exclude the tail.

The ordinary arm uses uniform starts within each of five equally likely tasks. The combined arm uses [safety-guided resets and recursive splits](JOINT.md). Its reset proposal puts 8/9 of the probability on a uniform draw and 1/9 on the highest-scoring tenth within each task. Both decisions use the same frozen three-class model. Every eight steps the combined arm inspects active states and may clone high-risk lanes. PPO visits every transition once per pass and [weights its loss contribution](COVERAGE.md). Both arms use unbounded latent actions during training. No action candidates are selected by the risk model.

For each sampling mode, the comparison checks that the old and new training runs share starting policy weights, worker seeds, training catalogs, material arrays, initial observation hashes and initial learning rate. For combined training it also checks the proposal hashes, classifier, inspection period and loss reduction. The ordinary and combined arms have different reset proposals. Independent training runs can diverge on the first rollout, even with the same settings.

### How the new objective works

A clean finish means assembly without a simultaneous abnormal joint condition, excessive assembly contact force or out-of-bounds termination. Each such safety failure costs one, even on the same action as assembly. A pure timeout also costs one. Other transitions, including clean assembly at the final action, pay zero. The [reward implementation](failure_only.py) uses the manager’s 0.04-second action interval to turn a rate of −25 into a single cost of −1. A solver fault invalidates the data and blocks checkpoint release.

This follows the failure-cost convention used by the Go2 reference. Go2 treats the bare step limit as truncation. NIST counts an unsuccessful timeout as a failed trial, so this implementation treats it as a true terminal. The simulation uses a 350-action training horizon with no timeout bootstrap. When a lane is overwritten to admit a copy, its old trajectory is interrupted. Its return still bootstraps from the original state before replacement. The [ledger](failure_report.py) checks actual environment rewards before those storage adjustments.

| Setting | Original | Failure cost |
|---|---|---|
| Terminal reward | +1 on the assembly flag | −1 on an unsuccessful finish |
| Auxiliary penalties | Action, action change, torque and abnormal termination | None |
| Discount γ | 0.995 | 1 |
| Timeout value bootstrap | Enabled | Disabled |
| Value initialization | Restored | Hidden layers restored, output layer zeroed |
| Optimizer | Restored | All 23 actor states kept, all 22 critic states cleared |
| GAE λ, entropy coefficient, adaptive target KL | 0.9, 0.006, 0.01 | 0.9, 0.006, 0.01 |

The undiscounted environment return under the new settings equals minus the failure indicator on a completed, uninterrupted trajectory. PPO uses finite rollouts, a learned value function, normalized advantages and an entropy term. Its training loss is not an exact evaluation failure rate. The [terminal translation check](REWARD.md#when-does-shifting-terminal-rewards-change-the-gradient) explains the special case where a constant objective shift leaves the expected policy gradient unchanged. Here several settings change together.

### Short checks

Each short check used 9,437,184 actions. Reward counters, optimizer state and catalog hashes were verified separately. Both short checks began from the same training checkpoint as the production runs.

| Run | Completions | Safety | Timeout | Reward −1 | Simultaneous | Copies | Cuts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Failure cost, ordinary | 143,737 | 1,723 | 346 | 2,069 | 6 | 0 | 0 |
| Failure cost, combined | 132,122 | 4,123 | 592 | 4,715 | 4 | 53,240 | 40,472 |

## Reproduction

Use the pinned environment and the [two-worker setup](JOINT.md#reproduction). From the original log directory, let `a` point to this source folder and `root` to the experiment storage containing validation8741, target20 and rollouts. The original inputs, logs and training checkpoints stay outside the repository.

1. Set `NIST_REWARD=five-failure`, `NIST_CAP=0`, `NIST_CONTINUE` to the verified 53,000 checkpoint and `NIST_RISK_PREFIX` to the StableScale20 prefix. Clear the RJ45 quota override, the alternative probe checkpoint and the half-run flag. The binary probe only measures risk. The entry point sets γ to 1.
2. In a fresh ordinary directory copy the two training catalogs from runA. Set `NIST_TARGET_DIR` to this directory and `NIST_RISK_MODE=control`. Leave combined sampling, the branch classifier, split audit and PPO reduction unset. Save verified control records for both workers.
3. Copy those control records, the same catalogs and the two proposal files from jointA into a fresh combined directory. Set `NIST_TARGET_DIR` accordingly, `NIST_RISK_MODE=tree`, `NIST_COMBINED=1`, `NIST_PPO_REDUCTION=loss`, `NIST_BRANCH_CAUSE` to StableEqual20.pt and `NIST_SPLIT_AUDIT` to the directory’s tree-1000 prefix.
4. First check both arms over 36 updates with workers 966 and 967. Use the checkA catalogs, checkJoint proposals and tree-36 prefix in separate directories. For production use 1,000 updates from the original starting policy, workers 66 and 67. Require solver verification before evaluation.

| Run | Ordinary directory / log stem | Combined directory / log stem |
|---|---|---|
| Short check | failureCheckControl / smokeFailControlA | failureCheckTree / smokeFailJointA |
| Production | failureControl / FailControlStableA | failureTree / FailJointStableA |

Evaluate each production checkpoint on validation8741 under the fixed [five-task protocol](README.md#evaluation-protocols). Keep the evaluation wrapper in its usual five-task mode, with no optimizer. Set `NIST_VALUE_AUDIT=1` on the two new validation runs. Save outcomes using the training log stem followed by `-54000`. Run the following checks with the original inputs available.

    export CUDA_VISIBLE_DEVICES=""
    ./pyfast "$a/test_failure_only.py"
    ./pyfast "$a/test_failure_report.py"
    ./pyfast "$a/test_failure_compare.py"
    ./pyfast "$a/test_policy_spread.py"
    ./pyfast "$a/test_value_probe.py"
    ./pyfast "$a/test_value_check.py"
    ./pyfast "$a/test_value_age.py"
    ./pyfast "$a/failure_compare.py" "$root/validation8741" "$root/target20" control tree > failureComparison.json
    ./pyfast "$a/policy_spread.py" "$root" failureComparison.json > policySpread.json
    ./pyfast "$a/value_check.py" "$root/validation8741" failureComparison.json > valueCheck.json
    ./pyfast "$a/value_age.py" "$root/validation8741" failureComparison.json valueCheck.json > valueAge.json

The [comparison](failureComparison.json) verifies each checkpoint, optimizer history, training and evaluation counts, disjoint catalogs, matched outcome transitions and paired slot intervals. The [action analysis](policySpread.json) checks checkpoint identifiers against that comparison before reading the validation clip counters. The [critic analysis](valueCheck.json) rechecks both deadlines against the matched report.

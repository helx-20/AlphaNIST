# Does the frozen risk score still find unsafe continuations?

## Plan recorded before replay

This analysis measures the ability of the **same** fixed classifier to identify unsafe continuations at different checkpoints. It has no role in selecting policies on the confirmation banks. The training comparison uses final equal-task success at equal simulator steps.

Freeze the 53,000 start, the original reward, zero entropy coefficient, mean-return screen at 54,000 and its continuation at 59,000. Bind hashes to the selection record and training logs. Run each actor stochastically, uncapped, with 350 actions available at reset. Reuse the separate diagnostic catalog and lane materials from `forkMain`. Sample each of five tasks with probability 0.2 and draw uniformly within task. Keep the same action and reset RNG seeds across policies. Since the trajectories diverge, treat the checks as paired within each policy only.

After 352 steps of warmup, inspect positive-age states at 96 instants eight actions apart. Compute the safety output from the three-class critic trained on equal numbers of steps per episode (`StableEqual20`, 426e2dbb). Retain the scores before actions, the original reset ID and catalog slot. Record the safety score every action as well, to measure capacity for more frequent checks. Never compare actions.

1. Within each task and time, take 20 tickets from each of four pools. Uniform tickets cover all eligible states. The previous broad rule uses the top 10%, 3% and 1% at total fan 2, 4 and 8. The current limited rule uses the top 1% and 0.25% at 2 and 4. Use the latter with both the all-step and equal-episode safety models. Each source contributes fan minus one extra tickets. Use a fresh random permutation of the pool before each reuse. Omit cells empty for any arm from all four. Report the number of distinct source frames.
2. Separately, use every extra ticket from the limited equal-episode rule. Match this total within each task across the 96 instants, once by rounding a multiple of the square root of the score (cap 4), once by rounding a multiple of the score (cap 8). Ties at a boundary favor earlier instants then lower lanes. These are retrospective allocation references with access to future **scores**. They do not use outcomes, have no instantaneous capacity limit and are separate from the live training algorithm.

Run two new stochastic continuations per issued ticket. Restore age, physical state, material, slot, observations, action history and warm state. Check live lane isolation, immediate state error, divergent actions, the time limit and solver faults. Report safety terminations per continuation and per 10,000 continuation steps, including the subset within five actions of insertion. Compare rules within policy with paired resampling of disjoint 8-inspection time blocks and, separately, catalog slots. Aggregate weight 1/fan over unsafe extra continuations by reset ID before computing concentration. This quantity excludes the original continuation and does not estimate PPO sample size.

Report observed training counts separately, in 1,000-update windows. The low-weight buckets contain the source after a split as well as its copies. A high failure yield alone says nothing about final policy success.

## Coverage on natural trajectories

The [coverage diagnostic](drift_hits.py) uses the original unbranched actions.
No replay outcomes are used. Include starts at ticks 352 through 1,112,
zero based, so every start has the full 350 actions available. Inspect all
eligible lanes through tick 1,461 **before** filtering by start. A check
immediately before a terminal action is one action from termination.
Count a start at most once per horizon and include first-action failures,
which cannot be selected after a positive age.

Compare the limited rank rule every eight actions with the score rule
every action, both before and after the latter's same-task room limit of
half the new resets. The score rule uses the fixed [training scales](SCORE.md).
All paths have unit weight and multiplier one throughout. A selection here
does not produce a copy, consume a future slot or reduce a future path's
remaining capacity. The rates describe opportunities under the natural
stream. Actual training and independent continuation outcomes are reported
separately.

## Checking the recorded scores

The original CPU reproduction did **not** meet its 0.0002 tolerance at 53,000.
The two largest absolute discrepancies were 0.000954 and 0.000916. Of 47,232
tickets, 618 and 3,129 respectively reached the tolerance. These counts
include repeated tickets. The saved outcomes and selected rows are unchanged.

The Isaac Lab entrypoint enables TF32 for CUDA matrix multiplications.
Before inspecting the independent continuation results, we added a
[same-device check](drift_precision.py). Reload the saved features into their
original lane numbers, keeping the batch size at 2,560. The classifier is
row-local, so unselected rows may be zero. Run each classifier on the same
GPU with the original backend settings and require a maximum discrepancy
below 0.000001. Disable TF32 on that GPU, repeat the forward pass, and require
agreement with the independent CPU FP32 pass within 0.0002. Keep the original
CPU versus simulator errors, counts and pass flag in each report, alongside
the matched comparisons. Neither scoring check changes any ticket or label.

## Findings

The fixed classifier kept finding safety failures after 6,000 more updates. Ranking by the equal-episode model produced 3.72, 5.70 and 4.75 times as many safety failures per action as uniform selection at the three checkpoints. These ratios describe new continuations. On the original trajectories, the same rank rule selected fewer than one in ten safety failures in the five actions before termination. We ran 283,152 fresh continuations across all rules and checkpoints.

![Safety failures and opportunities on natural trajectories](drift.png)

[中文图表](driftCN.png)

The chart compares the limited rank rule using the equal-episode classifier to uniform selection. The panel on the right uses the safety failures in a complete cohort of the original, unbranched trajectories. The [matched PPO comparison](EXTENSION.md) answers the separate question of whether test success on the reused screening bank changed.

### New continuations from the same inspection times

Each rule takes 20 tickets at every eligible task and time. Each ticket yields two stochastic trials. Uniform uses all eligible states as its pool. Broad ranks use the equal-episode classifier. All steps and Equal count apply identical limited ranks to their respective classifiers. A frame is a unique lane and inspection time. A start is a particular reset, which may appear in several frames.

| Policy | Rule | Trials | Frames | Starts | Actions | Unsafe | Unsafe % | Unsafe per 10k | In first 5 | Per 10k early actions | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | Uniform | 19,200 | 9,600 | 7,979 | 908,652 | 185 | 0.96% | 2.04 | 22 | 2.37 | 277 |
| 53,000 | Broad ranks | 19,200 | 7,580 | 5,149 | 1,540,174 | 569 | 2.96% | 3.69 | 125 | 13.06 | 555 |
| 53,000 | All steps | 19,200 | 2,176 | 1,228 | 1,788,891 | 1,036 | 5.40% | 5.79 | 205 | 21.51 | 1,141 |
| 53,000 | Equal count | 19,200 | 2,176 | 1,595 | 1,640,090 | 1,243 | 6.47% | 7.58 | 406 | 42.72 | 608 |
| 54,000 | Uniform | 19,200 | 9,600 | 8,086 | 836,277 | 89 | 0.46% | 1.06 | 11 | 1.19 | 344 |
| 54,000 | Broad ranks | 19,200 | 7,588 | 5,185 | 1,436,935 | 458 | 2.39% | 3.19 | 147 | 15.36 | 677 |
| 54,000 | All steps | 19,200 | 2,166 | 1,087 | 1,783,311 | 638 | 3.32% | 3.58 | 184 | 19.29 | 2,650 |
| 54,000 | Equal count | 19,200 | 2,166 | 1,561 | 1,495,271 | 907 | 4.72% | 6.07 | 350 | 36.76 | 606 |
| 59,000 | Uniform | 19,200 | 9,600 | 7,765 | 1,025,379 | 132 | 0.69% | 1.29 | 15 | 1.61 | 1,003 |
| 59,000 | Broad ranks | 19,200 | 7,532 | 4,577 | 1,826,569 | 678 | 3.53% | 3.71 | 142 | 14.85 | 2,662 |
| 59,000 | All steps | 19,200 | 2,148 | 816 | 2,172,120 | 1,367 | 7.12% | 6.29 | 122 | 12.80 | 6,418 |
| 59,000 | Equal count | 19,200 | 2,148 | 1,327 | 1,898,419 | 1,162 | 6.05% | 6.12 | 320 | 33.60 | 2,763 |

Unsafe per 10k uses all actions from insertion through termination. In first 5 counts safety failures in at most five actions from insertion. Per 10k early actions uses only the first five at-risk actions of each trial. The task table uses all continuation actions.

| Policy | Rule | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | Uniform | 1.83 | 1.70 | 1.84 | 1.31 | 2.98 |
| 53,000 | All steps | 6.39 | 6.27 | 0.60 | 11.17 | 6.71 |
| 53,000 | Equal count | 17.00 | 5.14 | 2.08 | 12.06 | 7.55 |
| 54,000 | Uniform | 2.48 | 0.55 | 0.69 | 0.80 | 1.29 |
| 54,000 | All steps | 9.69 | 2.72 | 1.04 | 1.07 | 4.60 |
| 54,000 | Equal count | 16.74 | 5.43 | 3.29 | 4.90 | 4.51 |
| 59,000 | Uniform | 2.64 | 1.06 | 0.71 | 1.54 | 1.12 |
| 59,000 | All steps | 6.86 | 2.78 | 0.24 | 8.96 | 13.13 |
| 59,000 | Equal count | 10.66 | 4.82 | 0.79 | 6.18 | 9.88 |

At 59,000 the two models found a similar number of safety failures per 10,000 actions. The ratio of equal count to all steps was 0.97 with a time-block interval of 0.73 to 1.33. Their timing differed. The equal-count model led to 320 safety failures within five actions of insertion versus 122 for the all-step model, and 2,763 pure timeouts versus 6,418. Some tickets reused the same frame. Counts of trials therefore overstate the number of different states tested.

### Equal ticket totals by task

Each additional ticket from the rank rule receives two trials. Square root and Linear use the same number of tickets per task, reallocating them across times using the fixed classifier. Extra continuations only contribute a weight of 1/fan per unsafe outcome. To obtain effective count, sum these weights by original start, square the grand total, and divide by the sum of squared start totals. The original path is absent. This diagnostic does not measure the PPO loss.

| Policy | Rule | Trials | Frames | Starts | Actions | Unsafe | Timeout | Unsafe per 10k | Unsafe starts | Weight sum | Effective count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | Rank | 5,888 | 2,176 | 1,595 | 543,426 | 382 | 233 | 7.03 | 195 | 139.3 | 81.1 |
| 53,000 | Square root | 5,888 | 2,409 | 1,724 | 553,099 | 341 | 241 | 6.17 | 191 | 142.7 | 75.6 |
| 53,000 | Linear | 5,888 | 1,563 | 1,173 | 558,888 | 450 | 214 | 8.05 | 170 | 127.3 | 59.6 |
| 54,000 | Rank | 5,864 | 2,166 | 1,561 | 497,546 | 238 | 245 | 4.78 | 118 | 90.5 | 53.0 |
| 54,000 | Square root | 5,864 | 2,445 | 1,709 | 498,856 | 218 | 242 | 4.37 | 116 | 92.7 | 64.3 |
| 54,000 | Linear | 5,864 | 1,616 | 1,178 | 510,858 | 274 | 237 | 5.36 | 107 | 84.4 | 57.5 |
| 59,000 | Rank | 5,832 | 2,148 | 1,327 | 608,989 | 363 | 917 | 5.96 | 118 | 138.5 | 28.9 |
| 59,000 | Square root | 5,832 | 2,405 | 1,443 | 620,272 | 354 | 949 | 5.71 | 126 | 151.9 | 32.1 |
| 59,000 | Linear | 5,832 | 1,594 | 992 | 604,768 | 451 | 844 | 7.46 | 103 | 129.7 | 22.5 |

Linear allocation produced the highest raw safety failure density in each row group, but it also reached the fewest distinct starts with at least one safety failure. At 59,000 its 451 failures came from 103 starts, compared with 363 from 118 for ranks. The per-action ratio was 1.25 and the slot interval included one. Increasing the fan changes both the quantity and the concentration of failures.

### Paired ratios and uncertainty

Ratios above one mean higher safety failure frequency in the numerator. Each interval uses 5,000 draws from [paired clusters](drift_stats.py), either 12 consecutive blocks of eight inspections or the sampled catalog slots. A slot can recur across time blocks. Resampling slots does not capture competition across slots. Both intervals condition on this policy and observed stream, and neither describes training variation. Empty draws, when shown, have a zero denominator and are omitted from the interval.

| Policy | Ratio | Per trial, time | Per trial, slot | Per action, time | Per action, slot |
|---|---:|---:|---:|---:|---:|
| 53,000 | Equal count / Uniform | 6.72 [5.49, 8.40] | 6.72 [5.05, 8.86] | 3.72 [3.00, 4.69] | 3.72 [2.69, 5.12] |
| 53,000 | Equal count / All steps | 1.20 [0.96, 1.56] | 1.20 [0.91, 1.73] | 1.31 [1.04, 1.71] | 1.31 [0.98, 1.91] |
| 53,000 | Equal count / Broad ranks | 2.18 [1.95, 2.45] | 2.18 [1.82, 2.54] | 2.05 [1.81, 2.32] | 2.05 [1.67, 2.47] |
| 53,000 | Square root / Rank | 0.89 [0.79, 1.00] | 0.89 [0.79, 1.00] | 0.88 [0.77, 1.00] | 0.88 [0.77, 0.99] |
| 53,000 | Linear / Rank | 1.18 [1.00, 1.37] | 1.18 [1.00, 1.34] | 1.15 [0.96, 1.35] | 1.15 [0.97, 1.33] |
| 54,000 | Equal count / Uniform | 10.19 [8.88, 11.66] | 10.19 [6.95, 14.42] | 5.70 [5.12, 6.33] | 5.70 [3.81, 8.24] |
| 54,000 | Equal count / All steps | 1.42 [1.24, 1.64] | 1.42 [1.02, 2.06] | 1.70 [1.48, 1.95] | 1.70 [1.16, 2.55] |
| 54,000 | Equal count / Broad ranks | 1.98 [1.75, 2.27] | 1.98 [1.56, 2.43] | 1.90 [1.69, 2.17] | 1.90 [1.48, 2.37] |
| 54,000 | Square root / Rank | 0.92 [0.78, 1.10] | 0.92 [0.76, 1.11] | 0.91 [0.77, 1.11] | 0.91 [0.75, 1.12] |
| 54,000 | Linear / Rank | 1.15 [0.99, 1.34] | 1.15 [0.94, 1.39] | 1.12 [0.95, 1.32] | 1.12 [0.91, 1.36] |
| 59,000 | Equal count / Uniform | 8.80 [7.06, 10.70] | 8.80 [5.95, 12.06] | 4.75 [3.79, 5.83] | 4.75 [3.13, 6.74] |
| 59,000 | Equal count / All steps | 0.85 [0.66, 1.13] | 0.85 [0.63, 1.27] | 0.97 [0.73, 1.33] | 0.97 [0.70, 1.50] |
| 59,000 | Equal count / Broad ranks | 1.71 [1.46, 1.96] | 1.71 [1.33, 2.11] | 1.65 [1.39, 1.91] | 1.65 [1.25, 2.07] |
| 59,000 | Square root / Rank | 0.98 [0.87, 1.10] | 0.98 [0.88, 1.12] | 0.96 [0.85, 1.09] | 0.96 [0.86, 1.10] |
| 59,000 | Linear / Rank | 1.24 [1.04, 1.40] | 1.24 [1.01, 1.45] | 1.25 [1.04, 1.42] | 1.25 [0.99, 1.48] |

### What the scores would have selected on unbranched trajectories

Starts through Timeout refer to complete episodes issued at ticks 352 through 1,112. Resets through Issued measure total room across all lanes at ticks 352 through 1,119. Counts after filtering by start are shown separately below.

| Policy | Starts | Actions | Unsafe | First-action unsafe | Timeout | Resets | Room | Requested | Issued |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [53,000](driftHits53000.json) | 31,405 | 1,946,664 | 439 | 33 | 88 | 31,677 | 14,899 | 56,520 | 14,462 |
| [54,000](driftHits54000.json) | 34,636 | 1,943,530 | 300 | 34 | 105 | 34,991 | 16,561 | 58,137 | 15,990 |
| [59,000](driftHits59000.json) | 30,685 | 1,946,206 | 337 | 31 | 306 | 30,953 | 14,522 | 68,153 | 14,330 |

Frames and copies count selections and proposed extra copies on paths in the complete cohort only. Starts counts unique selected episodes. Percentages use all safety failures in that cohort. The last two columns count selected episodes with timeout and clean outcomes at any lead.

| Policy | Opportunity | Frames | Copies | Starts | Last 5 actions | Last 32 actions | Any action | Any, timeout | Any, clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | Rank, every 8 | 2,163 | 2,915 | 1,581 | 31 (7.1%) | 64 (14.6%) | 84 (19.1%) | 21 | 1,476 |
| 53,000 | Score, requested | 26,941 | 56,131 | 4,141 | 102 (23.2%) | 150 (34.2%) | 186 (42.4%) | 43 | 3,912 |
| 53,000 | Score, with room limit | 9,640 | 14,398 | 2,344 | 64 (14.6%) | 112 (25.5%) | 137 (31.2%) | 25 | 2,182 |
| 54,000 | Rank, every 8 | 2,112 | 2,858 | 1,534 | 25 (8.3%) | 50 (16.7%) | 55 (18.3%) | 16 | 1,463 |
| 54,000 | Score, requested | 27,503 | 56,940 | 4,338 | 104 (34.7%) | 129 (43.0%) | 138 (46.0%) | 45 | 4,155 |
| 54,000 | Score, with room limit | 10,371 | 15,753 | 2,534 | 64 (21.3%) | 92 (30.7%) | 100 (33.3%) | 22 | 2,412 |
| 59,000 | Rank, every 8 | 2,122 | 2,872 | 1,310 | 30 (8.9%) | 52 (15.4%) | 60 (17.8%) | 77 | 1,173 |
| 59,000 | Score, requested | 31,446 | 66,845 | 4,145 | 128 (38.0%) | 142 (42.1%) | 161 (47.8%) | 156 | 3,828 |
| 59,000 | Score, with room limit | 9,606 | 14,168 | 2,023 | 68 (20.2%) | 89 (26.4%) | 101 (30.0%) | 76 | 1,846 |

The next two tables count safety failures. Only scores and Both use the limited room, per-action rule. The per-task entries show hits in the last five actions divided by all safety failures of that task.

| Policy | Window | Neither | Only ranks | Both | Only scores |
|---|---:|---:|---:|---:|---:|
| 53,000 | Last 5 | 373 | 2 | 29 | 35 |
| 53,000 | Last 32 | 322 | 5 | 59 | 53 |
| 53,000 | Any | 296 | 6 | 78 | 59 |
| 54,000 | Last 5 | 233 | 3 | 22 | 42 |
| 54,000 | Last 32 | 204 | 4 | 46 | 46 |
| 54,000 | Any | 196 | 4 | 51 | 49 |
| 59,000 | Last 5 | 269 | 0 | 30 | 38 |
| 59,000 | Last 32 | 247 | 1 | 51 | 38 |
| 59,000 | Any | 233 | 3 | 57 | 44 |

| Policy | Opportunity | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | Rank, every 8 | 6 / 76 | 4 / 73 | 2 / 50 | 4 / 54 | 15 / 186 |
| 53,000 | Score, requested | 23 / 76 | 14 / 73 | 6 / 50 | 18 / 54 | 41 / 186 |
| 53,000 | Score, with room limit | 14 / 76 | 6 / 73 | 5 / 50 | 12 / 54 | 27 / 186 |
| 54,000 | Rank, every 8 | 8 / 99 | 5 / 37 | 5 / 30 | 4 / 38 | 3 / 96 |
| 54,000 | Score, requested | 49 / 99 | 15 / 37 | 10 / 30 | 17 / 38 | 13 / 96 |
| 54,000 | Score, with room limit | 32 / 99 | 8 / 37 | 7 / 30 | 11 / 38 | 6 / 96 |
| 59,000 | Rank, every 8 | 5 / 117 | 9 / 41 | 3 / 29 | 6 / 56 | 7 / 94 |
| 59,000 | Score, requested | 44 / 117 | 23 / 41 | 3 / 29 | 21 / 56 | 37 / 94 |
| 59,000 | Score, with room limit | 22 / 117 | 15 / 41 | 3 / 29 | 16 / 56 | 12 / 94 |

At 59,000 the score rule with a room limit reached 68 of 337 safety failures in the last five actions, compared with 30 for ranks. It proposed 14,168 extra copies compared with 2,872. This is a comparison of rules with different copy budgets. The 31 first-action failures could never enter either pool. Of the other 306, 238 were missed by both rules over this window.

### RJ45 at the first action and afterward

This follow-up was added after inspecting the first two natural streams. Rank the first-frame safety scores of all complete RJ45 starts within each policy, including successful episodes and timeouts. Equal scores receive the best rank in the tie. The [calculation](drift_starts.py) also checks the worst tie rank. Top 10% uses the first floor(n/10) positions and reports both counts if ties change inclusion.

| Policy | Safety failure | Starts | Events | Slots | Most in one slot | Top 10% | Rank range | With peers | Other hits / pairs | Mean by index |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [53,000](driftStarts53000.json) | First | 6,157 | 22 | 9 | 6 | 22 | 6–293 | 21 | 60 / 76 | 81.0% |
| [53,000](driftStarts53000.json) | Later | 6,157 | 164 | 140 | 4 | 50 | 9–6066 | 163 | 60 / 620 | 11.0% |
| [54,000](driftStarts54000.json) | First | 6,751 | 24 | 7 | 6 | 24 | 7–351 | 24 | 76 / 97 | 83.3% |
| [54,000](driftStarts54000.json) | Later | 6,751 | 72 | 68 | 2 | 18 | 1–5622 | 70 | 8 / 287 | 3.4% |
| [59,000](driftStarts59000.json) | First | 6,023 | 20 | 6 | 7 | 20 | 6–319 | 19 | 72 / 83 | 89.5% |
| [59,000](driftStarts59000.json) | Later | 6,023 | 74 | 55 | 6 | 22 | 9–5023 | 71 | 64 / 279 | 26.0% |

Each safety failure is an index episode. Pair it with every other attempt from its own slot on the same stream. A hit means the other attempt failed in the same time category. The final column averages those repeat fractions equally over index episodes with at least one peer. Pairs reuse observations and do not simulate an online history. The separate [history proposal](HISTORY.md) uses only completed earlier cohorts.

The next table excludes first-action failures. Over the final five actions of each episode, consider only positive-age states. The columns show how many episodes passed the rank rule, requested a copy or received one after capacity limits, and the distribution of the maximum score in that window.

| Policy | Later failures | Active actions | Rank hits | Requested | Issued | Peak p10 | Median | Peak p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | 164 | 782 | 15 | 41 | 27 | 0.0063 | 0.0373 | 0.2685 |
| 54,000 | 72 | 339 | 3 | 13 | 6 | 0.0165 | 0.0307 | 0.1231 |
| 59,000 | 74 | 312 | 7 | 37 | 12 | 0.0222 | 0.0979 | 0.3330 |

In these streams every RJ45 safety failure at the first action ranked in the highest tenth at reset. They came from only six to nine slots per policy. In contrast, the upper tenth contained 50 of 164, 18 of 72 and 22 of 74 later failures. At 59,000, 37 later failures had a request in the final five actions, and 12 received a place. The diagnostic slots are separate from the training and validation catalogs.

### Paired first-action interventions on RJ45

The [diagnostic](drift_first.py) used all 174 RJ45 slots of the near-assembly category on the separate simulator panel. The 12 slots with any first-action safety failure at 53,000 or 54,000 received 128 lanes each. The remaining 162 received six or seven lanes each, for 1,024 comparison lanes. This deliberate selection cannot estimate prevalence or a bound on success.

Each condition uses the same initial observations, physical state and material for a given lane. Both policies use matched Gaussian noise. Raw retains the original sampled action. Capped applies the evaluation limit to the arm. Hold sets zero relative arm targets. A zero gripper command opens the fingers and a negative one closes them. Holding a target still engages the simulated controller. Each condition takes exactly one action. No command is selected for use in training or validation.

| Command | Selected unsafe | Contact | Abnormal | Out of bounds | All 128 failed | Other unsafe | Other slot mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| 53,000 raw | 730 | 730 | 0 | 0 | 2 | 0 | 0.00% |
| 54,000 raw | 658 | 658 | 0 | 0 | 1 | 0 | 0.00% |
| 53,000 capped | 730 | 730 | 0 | 0 | 2 | 0 | 0.00% |
| 54,000 capped | 662 | 662 | 0 | 0 | 1 | 0 | 0.00% |
| Hold, open | 0 | 0 | 0 | 0 | 0 | 0 | 0.00% |
| Hold, closed | 0 | 0 | 0 | 0 | 0 | 0 | 0.00% |
| Hold, 53,000 gripper | 0 | 0 | 0 | 0 | 0 | 0 | 0.00% |
| Hold, 54,000 gripper | 0 | 0 | 0 | 0 | 0 | 0 | 0.00% |
| 53,000 arm, open | 357 | 357 | 0 | 0 | 1 | 1 | 0.10% |
| 53,000 arm, closed | 741 | 741 | 0 | 0 | 3 | 1 | 0.10% |
| 54,000 arm, open | 247 | 247 | 0 | 0 | 1 | 0 | 0.00% |
| 54,000 arm, closed | 664 | 664 | 0 | 0 | 2 | 1 | 0.10% |
| Repeat 53,000 | 731 | 731 | 0 | 0 | 2 | 0 | 0.00% |

Unsafe counts a lane once, even when more than one safety condition fires. Contact is the simulator's assembly contact flag above 50 N. All 128 failed counts selected slots with a safety failure in every lane. Other slot mean gives each comparison slot equal weight. These results count first-action safety failures, with no later outcomes observed.

| Slot | 53k raw | 54k raw | 53k capped | 54k capped | Hold open | Hold closed | Only 53k raw | Only 54k raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4182 | 107 | 0 | 107 | 0 | 0 | 0 | 107 | 0 |
| 4206 | 128 | 7 | 128 | 7 | 0 | 0 | 121 | 0 |
| 4218 | 126 | 128 | 126 | 128 | 0 | 0 | 0 | 2 |
| 4250 | 0 | 13 | 0 | 17 | 0 | 0 | 0 | 13 |
| 4292 | 1 | 101 | 1 | 101 | 0 | 0 | 0 | 100 |
| 4305 | 1 | 0 | 1 | 0 | 0 | 0 | 1 | 0 |
| 4318 | 128 | 127 | 128 | 127 | 0 | 0 | 1 | 0 |
| 4319 | 107 | 125 | 107 | 125 | 0 | 0 | 0 | 18 |
| 4322 | 94 | 101 | 94 | 101 | 0 | 0 | 26 | 33 |
| 4324 | 9 | 56 | 9 | 56 | 0 | 0 | 2 | 49 |
| 4327 | 18 | 0 | 19 | 0 | 0 | 0 | 18 | 0 |
| 4329 | 11 | 0 | 10 | 0 | 0 | 0 | 11 | 0 |

Each count in the slot table is out of 128. The final two columns count discordant safety outcomes on the same lane. The [full report](driftFirst.json) and [independent checks on commands and flags](drift_first_report.py) include the gripper controls and a repeat of the initial policy command.

All first-action safety failures on the selected lanes involved contact. Setting the arm targets to zero eliminated them for one action with every tested gripper condition. Capping the arm commands changed the counts little. At 53,000 a repeat with the nominally identical original command yielded one additional failure, so single-lane differences warrant caution. This intervention changes the action and is confined to this simulator diagnostic.

| Policy | First command | Trials | Above cap | Above cap % | Mean arm norm | Mean max ratio |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | Safety failure | 730 | 228 | 31.2% | 10.05 | 0.87 |
| 53,000 | No safety failure | 806 | 362 | 44.9% | 11.53 | 1.20 |
| 54,000 | Safety failure | 658 | 146 | 22.2% | 9.69 | 0.83 |
| 54,000 | No safety failure | 878 | 416 | 47.4% | 11.86 | 1.26 |

Here the original command is grouped by its first-action safety outcome on the selected slots. Above cap means at least one of the seven arm commands exceeded the evaluation limit. Mean arm norm uses the Euclidean length of the uncapped arm vector. Mean max ratio averages the largest absolute joint command divided by its own limit. These pooled groups have different mixes of slots.

### What happened on the next action?

A second [diagnostic run](drift_follow.py) followed the first episode of each physical lane for up to 350 actions. The original policy used its own uncapped stochastic commands throughout. In the paired condition we zeroed only the seven arm commands on the first action, kept the gripper command, then used the unmodified policy. That action counted toward the limit. Policies received identical starting observations, material, state and Gaussian noise by lane and action index. Later observations could diverge. Automatic resets after the first termination do not contribute.

| Policy | Condition | N | Unsafe 1 | Unsafe 2 | Unsafe 3–5 | Unsafe later | Timeout | Clean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | Original | 1,536 | 729 | 5 | 21 | 49 | 8 | 724 |
| 53,000 | Hold first | 1,536 | 0 | 526 | 9 | 73 | 5 | 923 |
| 53,000 | Hold, original failed at 1 | 729 | 0 | 442 | 8 | 34 | 1 | 244 |
| 53,000 | Hold, other lanes | 807 | 0 | 84 | 1 | 39 | 4 | 679 |
| 54,000 | Original | 1,536 | 658 | 0 | 11 | 20 | 4 | 843 |
| 54,000 | Hold first | 1,536 | 0 | 595 | 2 | 60 | 7 | 872 |
| 54,000 | Hold, original failed at 1 | 658 | 0 | 392 | 0 | 19 | 3 | 244 |
| 54,000 | Hold, other lanes | 878 | 0 | 203 | 2 | 41 | 4 | 628 |

The two rows after Hold first for each policy partition the selected lanes by first-action safety in the original run of this second experiment. Gained counts an original failure followed by a clean result under the hold condition on the paired lane. Lost is the converse. The other slots are included separately with their observed lane counts.

| Policy | Group | Trials | Original clean | Hold clean | Gained | Lost | Net |
|---|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | Selected slots | 1,536 | 724 | 923 | 318 | 119 | +199 |
| 54,000 | Selected slots | 1,536 | 843 | 872 | 274 | 245 | +29 |
| 53,000 | Other slots | 1,024 | 957 | 931 | 59 | 85 | -26 |
| 54,000 | Other slots | 1,024 | 981 | 946 | 36 | 71 | -35 |

The hold often postponed contact by one action. Of the original first-action failures, 442 of 729 and 392 of 658 failed on action two after the hold. The final net change was +199 and +29 clean completions in the selected slots. The other slots lost 26 and 35. The first action can affect the outcome, but there is no basis here for an unconditional hold or for discarding these starts as impossible.

All conditions and the nominal one-action comparison appear in [the paired record](driftFollow.json), checked by [drift_follow_report.py](drift_follow_report.py). This experiment does not train a policy, modify validation, or show that a policy could learn the intervention.

### Observed training exposure

The first three rows are the screen and two independent training pairs. The remaining five are consecutive windows in the extended run. Each row compares one thousand updates per arm. The four central columns are safety failures per 10,000 actual training actions. Branches include the source and every descendant after the first split. Unsplit covers all other actions.

| Workers | End | Branch action share | Ordinary | All method | Branches | Unsplit | Branches / ordinary | All / ordinary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 66/67 | 54,000 | 17.17% | 1.466 | 1.747 | 4.309 | 1.216 | 2.940 | 1.192 |
| 70/71 | 54,000 | 17.10% | 1.343 | 1.681 | 4.113 | 1.180 | 3.063 | 1.252 |
| 72/73 | 54,000 | 17.27% | 1.442 | 1.817 | 4.511 | 1.254 | 3.128 | 1.260 |
| 68/69 | 55,000 | 16.69% | 1.060 | 1.330 | 3.831 | 0.829 | 3.613 | 1.254 |
| 68/69 | 56,000 | 16.88% | 1.047 | 1.327 | 3.794 | 0.826 | 3.623 | 1.267 |
| 68/69 | 57,000 | 17.23% | 1.067 | 1.432 | 3.822 | 0.934 | 3.581 | 1.342 |
| 68/69 | 58,000 | 17.86% | 1.155 | 1.454 | 3.670 | 0.973 | 3.177 | 1.259 |
| 68/69 | 59,000 | 18.45% | 1.199 | 1.438 | 3.747 | 0.916 | 3.124 | 1.199 |

Over the three initial training pairs the branches received about 17% of actions, and the full sampler collected 19% to 26% more safety failures per action than ordinary PPO. The last continuation window still yielded 20% more. This evidence weighs against a complete loss of ranking ability as an explanation for weak policy gains. It does not distinguish errors in the learning updates from limitations in which starts were reached.

### Integrity and reproduction

Each linked report includes the policy hash, exact source and replay digests, and the maximum discrepancies from the saved states. The 480 task and time combinations use the same calendar across all three policies. The same-device inference and CPU checks are also reported per distinct frame.

| Policy | Replay | Paired cells | Equal-budget tickets per rule | Replay ticks | Matched GPU error, all steps | Matched GPU error, equal count | Max state error |
|---|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | [95cc37b7](drift53000.json) | 480 | 2,944 | 3,352 | 0.00e+0 | 0.00e+0 | 1.91e-6 |
| 54,000 | [53e86be4](drift54000.json) | 480 | 2,932 | 3,152 | 0.00e+0 | 0.00e+0 | 1.91e-6 |
| 59,000 | [23905179](drift59000.json) | 480 | 2,916 | 3,816 | 0.00e+0 | 0.00e+0 | 1.91e-6 |

| Policy | Classifier | Original max | Tickets ≥ 0.0002 | Frames ≥ 0.0002 | Same CUDA max | FP32 max |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | All steps | 9.536e-4 | 618 / 47,232 | 39 / 18,703 | 0.00e+0 | 2.09e-7 |
| 53,000 | Equal count | 9.159e-4 | 3,129 / 47,232 | 207 / 18,703 | 0.00e+0 | 2.98e-7 |
| 54,000 | All steps | 6.854e-4 | 638 / 47,196 | 54 / 18,767 | 0.00e+0 | 2.38e-7 |
| 54,000 | Equal count | 1.066e-3 | 3,295 / 47,196 | 239 / 18,767 | 0.00e+0 | 3.58e-7 |
| 59,000 | All steps | 9.476e-4 | 2,031 / 47,148 | 161 / 18,565 | 0.00e+0 | 2.38e-7 |
| 59,000 | Equal count | 1.326e-3 | 3,558 / 47,148 | 251 / 18,565 | 0.00e+0 | 2.98e-7 |

Original max compares the FP32 CPU pass with simulator scores. Same CUDA max compares the simulator with matched CUDA inference. FP32 max compares CPU and CUDA with TF32 disabled.

Reproduce the [training counts](driftTraining.json) and the [replay analysis](drift_report.py) in the log directory. The weights and raw states remain on the training host. The stored precision record is generated once by drift_precision.py on the original GPU.

    a=../AlphaNIST/official
    ./pyfast "$a/drift_training.py" full > driftTraining.json
    for i in 53000 54000 59000; do
        ./pyfast "$a/drift_report.py" "$root" "$i" > "drift$i.json"
        ./pyfast "$a/drift_hits.py" "$root" "$i" > "driftHits$i.json"
        ./pyfast "$a/drift_starts.py" "$root" "$i" > "driftStarts$i.json"
    done
    ./pyfast "$a/drift_first_report.py" "$root" > driftFirst.json
    ./pyfast "$a/drift_follow_report.py" "$root" > driftFollow.json
    ./pyfast "$a/drift_plot.py" . drift.png
    ./pyfast "$a/drift_plot.py" . driftCN.png --zh

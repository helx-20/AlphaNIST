# What reaches the learner after combined sampling?

The [held-out comparison](JOINT.md#held-out-results) evaluates the resulting policies. This page separates simulator output, exposure during one pass of proximal policy optimization (PPO), and concentration of loss coefficients. The underlying [training and evaluation report](jointComparison.json) shares its ordinary reference with [target20.json](target20.json). Each rate per 10,000 steps uses that row’s own simulator budget. All counts refer to the entire run through the named checkpoint.

- **Ordinary** draws tasks equally and initial slots uniformly within task. It uses every transition with coefficient one.
- **Full loss** assigns about 20% of starts to the highest-scoring tenth and inspects live trajectories every eight steps. It uses every transition in each of five passes, with the normalized sampling weight in the loss.
- **Matched draw** starts a separate training run from the same model with the same catalogs, reset proposal, inspection schedule and optimizer budget as full loss. It draws a list proportional to the weights once per rollout and reuses that list for five passes.
- **Full loss 2k** includes the first 1,000 full-loss updates and the next 1,000. It has twice the simulation budget and shares its first half with full loss.

## Collection

A safety failure takes precedence over simultaneous success or timeout. A timeout here is a failure without a safety flag. The 350-action training horizon and uncapped policy differ from the 375-action capped evaluation. Each production run logged zero solver faults.

| Run | Completions | Failures | Safety | Timeout | Failures / 10k | Safety / 10k | Failure rate ratio | Safety rate ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 4,363,884 | 77,404 | 67,669 | 9,735 | 2.953 | 2.581 | 1.000× | 1.000× |
| Full loss | 3,856,804 | 164,014 | 146,273 | 17,741 | 6.257 | 5.580 | 2.119× | 2.162× |
| Matched draw | 3,817,782 | 165,202 | 147,503 | 17,699 | 6.302 | 5.627 | 2.134× | 2.180× |
| Full loss 2k | 7,753,930 | 322,093 | 285,484 | 36,609 | 6.143 | 5.445 | 2.081× | 2.109× |

The last two ratios compare counts per step against ordinary. The next table gives the task breakdown as **collected failures / collected safety failures / distinct failures used**.

| Run | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|
| Ordinary | 12,841 / 12,661 / 12,841 | 10,110 / 9,008 / 10,110 | 9,215 / 8,262 / 9,215 | 9,431 / 8,023 / 9,431 | 35,807 / 29,715 / 35,807 |
| Full loss | 36,186 / 34,532 / 36,186 | 20,328 / 18,754 / 20,328 | 18,065 / 16,699 / 18,065 | 18,908 / 16,469 / 18,908 | 70,527 / 59,819 / 70,527 |
| Matched draw | 37,936 / 36,477 / 9,693 | 18,105 / 16,522 / 6,803 | 18,396 / 16,922 / 6,964 | 20,937 / 18,542 / 6,845 | 69,828 / 59,040 / 25,333 |
| Full loss 2k | 67,945 / 64,404 / 67,945 | 37,565 / 34,707 / 37,565 | 34,708 / 32,016 / 34,708 | 36,050 / 31,837 / 36,050 | 145,825 / 122,520 / 145,825 |

## Coverage in a PPO pass

A **reset** is one start on one worker at a particular time and lane. All of its copies inherit the reset identity. A **slot** is a catalog entry that can be sampled on many separate resets. In every table, distinct terminals count each physical transition at most once even if the draw repeats it.

| Run | Failures used | Resets | Slots | Safety failures used | Safety resets | Safety slots |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 77,404 | 77,404 | 11,453 | 67,669 | 67,669 | 11,344 |
| Full loss | 164,014 | 109,414 | 10,406 | 146,273 | 99,791 | 10,249 |
| Matched draw | 55,638 | 54,836 | 10,336 | 49,439 | 48,764 | 10,158 |
| Full loss 2k | 322,093 | 219,636 | 12,030 | 285,484 | 200,407 | 11,969 |

| Run | Collected steps | Distinct steps used | Failure appearances | Failures omitted | Repeat appearances | Failure coefficient sum | Safety coefficient sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 262,144,000 | 262,144,000 | 77,404 | 0 | 0 | 77,404 | 67,669 |
| Full loss | 262,144,000 | 262,144,000 | 164,014 | 0 | 0 | 99,331 | 87,334 |
| Matched draw | 262,144,000 | 132,534,942 | 99,917 | 109,564 | 44,279 | 99,917 | 87,456 |
| Full loss 2k | 524,288,000 | 524,288,000 | 322,093 | 0 | 0 | 204,393 | 179,894 |

Each worker collects one 32-action rollout per environment each update. The training budget counts each action once. Multiply appearances by five to recover optimizer visits. Counting a terminal does not measure its gradient. Earlier actions may receive credit through advantage estimates as well.

| Run | Safety in actions 1–5 | Later safety | Later resets | Later slots |
|---|---:|---:|---:|---:|
| Ordinary | 9,071 | 58,598 | 58,598 | 11,039 |
| Full loss | 17,285 | 128,988 | 86,283 | 9,867 |
| Matched draw | 8,442 | 40,997 | 40,382 | 9,763 |
| Full loss 2k | 32,583 | 252,901 | 174,557 | 11,673 |

The age in this table runs from the **original reset**. Full loss includes 128,988 later safety failures from 86,283 resets, compared with 58,598 from as many resets in ordinary training. The increase extends beyond immediate contact at reset.

### Same collected batches under either reduction

| Run supplying the data | All rows, safety | Resets | Slots | Reset ESS | Draw, safety | Resets | Slots | Reset ESS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full loss | 146,273 | 99,791 | 10,249 | 44,666 | 49,331 | 48,674 | 10,149 | 40,578 |
| Matched draw | 147,503 | 100,880 | 10,243 | 44,703 | 49,439 | 48,764 | 10,158 | 40,575 |
| Full loss 2k | 285,484 | 200,407 | 11,969 | 90,985 | 100,463 | 99,213 | 11,934 | 83,022 |

Each row holds the collected batches fixed. In the full-loss run, the recorded draw was unused. In the matched draw run, it was the actual optimizer input. Comparing the two sets of columns in one row isolates which data survive selection. Changing the reduction during training can also change every future rollout.

The first collection already differed **before any update**. With the same model, seed settings, initial observations and proposal, full loss completed 2,343 trajectories with 220 safety failures. Matched draw completed 2,345 with 212. One of the latter also raised the success flag. The training sessions are matched by configuration. Only the within-row comparison holds the sampled transitions fixed.

### How many distinct terminals should a draw keep?

For each worker and rollout, let a be the transition weight divided by the mean weight on that worker. Systematic resampling draws a row either ⌊a⌋ or ⌈a⌉ times. Its expected count is a and the probability of at least one appearance is min(1, a). Sum the latter over failure terminals to predict distinct coverage. The sampler reuses one list across the five passes. Repetition across passes cannot recover a missed row.

| Data | Cause | Collected | Expected draws | Draws | Expected distinct | Distinct | Extra repeats |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full loss | All failures | 164,014 | 99,331 | 99,493 | 55,307 | 55,374 | 44,119 |
| Full loss | Safety | 146,273 | 87,334 | 87,402 | 49,320 | 49,331 | 38,071 |
| Full loss | Timeout | 17,741 | 11,997 | 12,091 | 5,987 | 6,043 | 6,048 |
| Matched draw | All failures | 165,202 | 99,770 | 99,917 | 55,585 | 55,638 | 44,279 |
| Matched draw | Safety | 147,503 | 87,294 | 87,456 | 49,411 | 49,439 | 38,017 |
| Matched draw | Timeout | 17,699 | 12,475 | 12,461 | 6,174 | 6,199 | 6,262 |
| Full loss 2k | All failures | 322,093 | 204,393 | 204,624 | 112,520 | 112,672 | 91,952 |
| Full loss 2k | Safety | 285,484 | 179,894 | 179,997 | 100,387 | 100,463 | 79,534 |
| Full loss 2k | Timeout | 36,609 | 24,499 | 24,627 | 12,134 | 12,209 | 12,418 |

Expectations sum the predictions made conditional on each collected rollout, rounded only at the end. They do not predict the trajectory of a different policy. The audit checks recorded failure counts, visits, distinct terminals and expected visits against both workers’ records at every update. Full loss logs an unused draw on each batch.

## Initial scores and support

The high set includes 1,639 of the 16,384 worker-specific slots, determined by the frozen safety score within each task. The same partition is applied to ordinary. The four percentages for starts and steps are shares assigned to the high set. The final percentage gives that set’s share of safety loss coefficients per pass.

| Run | Starts | Weighted starts | Steps | Weighted steps | Safety coefficient share |
|---|---:|---:|---:|---:|---:|
| Ordinary | 10.01% | 10.01% | 12.57% | 12.57% | 23.88% |
| Full loss | 20.00% | 10.00% | 56.65% | 12.51% | 20.49% |
| Matched draw | 20.00% | 10.00% | 57.10% | 12.56% | 21.16% |
| Full loss 2k | 19.99% | 10.00% | 56.68% | 12.47% | 19.66% |

| Run | Set | Available slots | Safety collected | Safety used | Resets used | Slots used | Slots gained | Slots lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | High | 1,639 | 16,162 | 16,162 | 16,162 | 1,513 | — | — |
| Ordinary | Other | 14,745 | 51,507 | 51,507 | 51,507 | 9,831 | — | — |
| Full loss | High | 1,639 | 104,005 | 104,005 | 64,297 | 1,584 | 106 | 35 |
| Full loss | Other | 14,745 | 42,268 | 42,268 | 35,494 | 8,665 | 817 | 1,983 |
| Matched draw | High | 1,639 | 106,074 | 17,884 | 17,499 | 1,557 | 102 | 58 |
| Matched draw | Other | 14,745 | 41,429 | 31,555 | 31,265 | 8,601 | 803 | 2,033 |
| Full loss 2k | High | 1,639 | 199,499 | 199,499 | 127,271 | 1,625 | — | — |
| Full loss 2k | Other | 14,745 | 85,985 | 85,985 | 73,136 | 10,344 | — | — |

Gains and losses count slots with at least one safety failure entering PPO relative to ordinary at the same budget. The ordinary comparison ends at 1,000 updates, so the longer run has no matched counts for gains or losses. A lost slot may still appear in training with a success. At 1,000 updates full loss covers 923 safety slots missing from ordinary, while missing 2,018 ordinary safety slots. Many new paths start in the high set. Among other starts, the number of safety resets reaching PPO falls from 51,507 to 35,494.

### Task breakdown at equal simulator steps

Each reset column splits the number of original starts with a safety failure in PPO into **high / other**. Slot counts combine both groups. The comparison covers 1,000 updates per arm.

| Task | Ordinary resets | Full loss resets | Draw resets | Ordinary slots | Full loss slots | Draw slots |
|---|---:|---:|---:|---:|---:|---:|
| Large gear | 4,224 / 8,437 | 14,405 / 6,154 | 4,085 / 5,204 | 1,843 | 1,602 | 1,560 |
| 16 mm peg | 2,062 / 6,946 | 9,017 / 4,714 | 2,144 / 3,966 | 2,176 | 1,928 | 1,906 |
| 12 mm peg | 2,089 / 6,173 | 9,381 / 4,231 | 2,568 / 3,793 | 2,276 | 2,052 | 1,982 |
| 8 mm rod | 1,779 / 6,244 | 7,724 / 4,242 | 2,129 / 3,855 | 2,263 | 1,931 | 1,987 |
| RJ45 | 6,008 / 23,707 | 23,770 / 16,153 | 6,573 / 14,447 | 2,786 | 2,736 | 2,723 |

Full loss represents more high-scoring safety resets and fewer other safety resets in every task. RJ45 accounts for only 50 of the net decrease of 1,095 slots. Its high set already had a safety failure in all 336 slots during ordinary training. More failures from those slots mainly give additional paths from known initial conditions.

### First and second halves of the full-loss run

Each cell shows **first 1,000 / next 1,000** updates of the same uninterrupted trajectory. Safety counts and steps add across the two windows. A reset or slot can appear in both, so cumulative unique counts cannot be differenced to obtain the second window’s unique count. Weighted rates use the sum of safety weights divided by the sum of step weights within the same task and window.

| Task | Steps | Safety failures | Safety / 10k | Weighted safety / 10k |
|---|---:|---:|---:|---:|
| Large gear | 30,465,465 / 30,193,054 | 34,532 / 29,872 | 11.335 / 9.894 | 4.842 / 4.891 |
| 16 mm peg | 51,691,116 / 51,160,506 | 18,754 / 15,953 | 3.628 / 3.118 | 2.299 / 2.351 |
| 12 mm peg | 53,222,170 / 52,901,819 | 16,699 / 15,317 | 3.138 / 2.895 | 2.179 / 2.219 |
| 8 mm rod | 46,489,159 / 45,974,488 | 16,469 / 15,368 | 3.543 / 3.343 | 2.114 / 2.345 |
| RJ45 | 80,276,090 / 81,914,133 | 59,819 / 62,701 | 7.452 / 7.654 | 5.002 / 5.401 |

The second half produced 139,211 safety terminals versus 146,273 in the first half. RJ45 was the only task with a higher raw safety count per step in the second half. Weighted safety failures per step increased in all five tasks. These measurements reflect both the evolving policy and the states it visited.

## Concentration

For each cause, sum the per-pass coefficients within an individual terminal, a reset or a slot. For group sums c, the effective sample size (ESS) below is (Σ c)² / Σ c², rounded to the nearest integer. An ESS is a concentration statistic. It does not account for covariance, return magnitude, clipping or the direction of a gradient.

| Run | Failure terminals | Resets | Slots | Safety terminals | Safety resets | Safety slots |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 77,404 | 77,404 | 2,722 | 67,669 | 67,669 | 2,800 |
| Full loss | 50,572 | 50,112 | 3,503 | 45,067 | 44,666 | 3,648 |
| Matched draw | 46,244 | 45,857 | 3,376 | 40,906 | 40,575 | 3,570 |
| Full loss 2k | 102,909 | 102,078 | 3,834 | 91,701 | 90,985 | 4,084 |

At 1,000 updates, full loss covers more resets with safety failures than ordinary. Its loss coefficients concentrate on fewer resets. At the slot level its safety ESS increases despite a smaller number of covered slots. The coefficients are more evenly distributed across the slots that remain.

| Run | Terminal group | Safety collected | Used | Resets used | Coefficient sum | Share of sum | Share of reset squares |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full loss | Split | 102,923 | 102,923 | 56,441 | 9,562 | 10.95% | 1.92% |
| Full loss | Untouched | 12,800 | 12,800 | 12,800 | 10,339 | 11.84% | 5.72% |
| Full loss | Retained | 30,550 | 30,550 | 30,550 | 67,433 | 77.21% | 92.36% |
| Matched draw | Split | 104,100 | 9,716 | 9,041 | 9,716 | 11.11% | 5.96% |
| Matched draw | Untouched | 12,858 | 9,178 | 9,178 | 10,330 | 11.81% | 6.70% |
| Matched draw | Retained | 30,545 | 30,545 | 30,545 | 67,410 | 77.08% | 87.33% |
| Full loss 2k | Split | 196,786 | 196,786 | 111,709 | 18,508 | 10.29% | 1.75% |
| Full loss 2k | Untouched | 24,665 | 24,665 | 24,665 | 20,075 | 11.16% | 5.37% |
| Full loss 2k | Retained | 64,033 | 64,033 | 64,033 | 141,310 | 78.55% | 92.88% |

Split trajectories end with branch multiplier below one. Untouched trajectories have multiplier one. A retained low-scoring partner has multiplier two. Each reset belongs to just one group, so the squared sums at the reset level add across groups. In the full-loss run at 1,000 updates, the retained partners account for 92.36% of the sum of squared safety coefficients by reset. The [learner audit](COVERAGE.md) describes normalization.

### Collection weights before PPO

| Run | Weighted steps | Weighted failures | Failures / 10k weighted steps | Step ESS fraction | Safety mass | Safety terminal ESS | Reset ESS | Slot ESS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 262,144,000 | 77,404 | 2.953 | 100.000% | 67,669 | 67,669 | 67,669 | 2,800 |
| Full loss | 239,052,939 | 90,563 | 3.788 | 46.678% | 79,624 | 45,080 | 44,679 | 3,646 |
| Matched draw | 238,387,483 | 90,699 | 3.805 | 46.511% | 79,354 | 45,119 | 44,722 | 3,585 |
| Full loss 2k | 478,353,016 | 186,470 | 3.898 | 46.693% | 164,114 | 91,721 | 91,004 | 4,083 |

These weights multiply the reset ratio by the current branch multiplier. Their empirical sum can change as episodes end. The table uses those products before normalization or integer resampling. It is separate from the coefficient tables above. Neither set of counts is a validation success rate.

## How much did further splits reveal?

The [path and source audit](jointTiers.json) covers only resets that split. It traces the continuing source through every subsequent split. Each newly created copy starts its own path. Crediting safety failures first to the original, then to the first set of extra copies, then to all later copies gives a disjoint count of **new resets** with safety failures. The order is by ancestry. A copy may terminate before the corresponding source.

| Run | Path | Paths | Suffix steps | Safety terminals | New resets | Original succeeded | Resets in draw |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full loss | Original | 307,839 | 23,495,287 | 14,925 | 14,925 | 0 | 3,864 |
| Full loss | First copies | 964,565 | 77,168,995 | 55,592 | 30,755 | 30,413 | 4,325 |
| Full loss | Later copies | 510,855 | 41,191,504 | 32,406 | 10,761 | 10,577 | 698 |
| Matched draw | Original | 301,667 | 23,382,903 | 15,252 | 15,252 | 0 | 3,919 |
| Matched draw | First copies | 950,531 | 77,254,432 | 57,064 | 31,415 | 31,066 | 4,385 |
| Matched draw | Later copies | 511,207 | 41,553,053 | 31,784 | 10,810 | 10,664 | 737 |
| Full loss 2k | Original | 621,592 | 47,084,952 | 28,868 | 28,868 | 0 | 7,286 |
| Full loss 2k | First copies | 1,949,144 | 155,303,679 | 106,568 | 61,751 | 61,047 | 8,640 |
| Full loss 2k | Later copies | 1,013,286 | 81,307,752 | 61,350 | 21,090 | 20,717 | 1,374 |

The last two columns describe the resets newly credited to that row. “Original succeeded” counts cases where the continuing original path finished successfully. “Resets in draw” requires some safety failure from that reset to enter a single systematic draw. Only the matched draw run trains on this draw. Identical failure records can make reset matches ambiguous. When necessary, the table gives the minimum and maximum compatible counts using the [matching rule](TREE.md#distinct-paths-in-a-combined-run).

In the 1,000-update full-loss run, 10,761 resets had a safety failure **only on a path added at a later split**. Of those, 10,577 original paths succeeded, 165 timed out and 19 were still active. Full loss used the safety failures from all 10,761 resets. A draw on the same data represented 698. Splitting consumed lanes that could otherwise have produced new starts. This accounting cannot estimate the net effect of removing later splits.

Restricting the comparison to starts with all 350 actions available removes the last partial episodes without selecting on outcome. Each of the three middle counts credits a reset once.

| Run | Eligible split resets | Original | First copies needed | Later copies needed | Original succeeded among later group |
|---|---:|---:|---:|---:|---:|
| Full loss | 304,527 | 14,791 | 30,443 | 10,670 | 10,505 |
| Matched draw | 298,447 | 15,100 | 31,106 | 10,728 | 10,605 |
| Full loss 2k | 618,083 | 28,727 | 61,434 | 20,999 | 20,647 |

## What the scores selected

| Run | Splits | Further splits | Extra copies | Within-rollout cuts | Resets with success and failure | High starts | Weighted high starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full loss | 661,400 | 353,561 | 1,475,420 | 1,106,096 | 58,864 | 20.002% | 10.003% |
| Matched draw | 657,000 | 355,333 | 1,461,738 | 1,097,190 | 59,847 | 20.001% | 10.003% |
| Full loss 2k | 1,321,484 | 699,892 | 2,962,430 | 2,221,244 | 117,034 | 19.994% | 9.999% |

Internal cuts stop an advantage estimate before a replaced lane continues from an unrelated state. The computation uses the last value prediction for the displaced lane. The cut contributes no failure label.

For the 1,000-update full-loss run, requested numbers include the source. The realized numbers also include it. The first five actions below start at the **copy event** and end before another split is possible. A later safety or timeout rate follows each eligible child through its remaining horizon, including these five actions. At each further split it divides the child’s contribution among descendants in proportion to their branch weights.

| Split | Requested | Events | Actual 8 / 4 / 2 | New copies | Safety in five actions | Eligible copies | Subsequent safety | Subsequent timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First | 8 | 74,658 | 74,610 / 40 / 8 | 522,398 | 10,279 (1.97%) | 516,816 | 6.76% | 0.58% |
| First | 4 | 111,209 | 0 / 104,493 / 6,716 | 320,195 | 3,203 (1.00%) | 316,658 | 4.93% | 0.52% |
| First | 2 | 121,972 | 0 / 0 / 121,972 | 121,972 | 970 (0.80%) | 120,687 | 3.76% | 0.41% |
| Further | 8 | 44,352 | 5,418 / 14,233 / 24,701 | 105,326 | 2,569 (2.44%) | 104,244 | 9.02% | 1.44% |
| Further | 4 | 137,724 | 0 / 48,160 / 89,564 | 234,044 | 3,304 (1.41%) | 231,718 | 6.22% | 1.16% |
| Further | 2 | 171,485 | 0 / 0 / 171,485 | 171,485 | 1,953 (1.14%) | 169,876 | 4.90% | 1.24% |

For observed splits only, the branch weight floor and the supply of low-risk pairs can each reduce the number of copies. An event with no copies leaves no record. The following rates follow each eligible source and its copies through the horizon. The first two safety columns weight events equally, averaging copies within event. The last two columns weight copies equally, so an eight-way event contributes seven copies.

| Run | Copies lost to floor | Copies lost to capacity | Source safety by event | Copy safety by event | Safety by copy | Timeout by copy |
|---|---:|---:|---:|---:|---:|---:|
| Full loss | 376,762 | 21,144 | 5.48% | 5.49% | 5.97% | 0.78% |
| Matched draw | 377,294 | 21,210 | 5.54% | 5.56% | 6.09% | 0.77% |
| Full loss 2k | 750,590 | 42,868 | 5.25% | 5.26% | 5.67% | 0.81% |

The pooled copy rate differs from the event average because the top band supplies more copies. Ancestor and descendant events may describe overlapping futures. Use the path table for disjoint counts and the conditional rates here to assess the ranking. Neither identifies how changing the inspection schedule would affect a new policy.

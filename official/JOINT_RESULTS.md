# What reaches the learner after combined sampling?

The [held-out comparison](JOINT.md#held-out-results) evaluates the resulting policies. This page separates simulator output, exposure during one pass of proximal policy optimization (PPO), and concentration of loss coefficients. The underlying [training and evaluation report](jointComparison.json) shares its ordinary reference with [target20.json](target20.json). Each rate per 10,000 steps uses that row’s own simulator budget. All counts refer to the entire run through the named checkpoint.

- **Ordinary** draws tasks equally and initial slots uniformly within task. It uses every transition with coefficient one.
- **Full loss** assigns about 20% of starts to the highest-scoring tenth and inspects live trajectories every eight steps. It uses every transition in each of five passes, with the normalized sampling weight in the loss.

## Collection

A safety failure takes precedence over simultaneous success or timeout. A timeout here is a failure without a safety flag. The 350-action training horizon and uncapped policy differ from the 375-action capped evaluation. Each production run logged zero solver faults.

| Run | Completions | Failures | Safety | Timeout | Failures / 10k | Safety / 10k | Failure rate ratio | Safety rate ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 4,363,884 | 77,404 | 67,669 | 9,735 | 2.953 | 2.581 | 1.000× | 1.000× |
| Full loss | 3,856,804 | 164,014 | 146,273 | 17,741 | 6.257 | 5.580 | 2.119× | 2.162× |

The last two ratios compare counts per step against ordinary. The next table gives the task breakdown as **collected failures / collected safety failures / distinct failures used**.

| Run | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|
| Ordinary | 12,841 / 12,661 / 12,841 | 10,110 / 9,008 / 10,110 | 9,215 / 8,262 / 9,215 | 9,431 / 8,023 / 9,431 | 35,807 / 29,715 / 35,807 |
| Full loss | 36,186 / 34,532 / 36,186 | 20,328 / 18,754 / 20,328 | 18,065 / 16,699 / 18,065 | 18,908 / 16,469 / 18,908 | 70,527 / 59,819 / 70,527 |

## Coverage in a PPO pass

A **reset** is one start on one worker at a particular time and lane. All of its copies inherit the reset identity. A **slot** is a catalog entry that can be sampled on many separate resets. In every table, distinct terminals count each physical transition at most once even if the draw repeats it.

| Run | Failures used | Resets | Slots | Safety failures used | Safety resets | Safety slots |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 77,404 | 77,404 | 11,453 | 67,669 | 67,669 | 11,344 |
| Full loss | 164,014 | 109,414 | 10,406 | 146,273 | 99,791 | 10,249 |

| Run | Collected steps | Distinct steps used | Failure appearances | Failures omitted | Repeat appearances | Failure coefficient sum | Safety coefficient sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 262,144,000 | 262,144,000 | 77,404 | 0 | 0 | 77,404 | 67,669 |
| Full loss | 262,144,000 | 262,144,000 | 164,014 | 0 | 0 | 99,331 | 87,334 |

The simulator collects one rollout per update. The training budget counts each action once. Multiply appearances by five to recover optimizer visits. Counting a terminal does not measure its gradient. Earlier actions may receive credit through advantage estimates as well.

| Run | Safety in actions 1–5 | Later safety | Later resets | Later slots |
|---|---:|---:|---:|---:|
| Ordinary | 9,071 | 58,598 | 58,598 | 11,039 |
| Full loss | 17,285 | 128,988 | 86,283 | 9,867 |

The age in this table runs from the **original reset**. Full loss includes 128,988 later safety failures from 86,283 resets, compared with 58,598 from as many resets in ordinary training. The increase extends beyond immediate contact at reset.

### Same collected batches under either reduction

| Run supplying the data | All rows, safety | Resets | Slots | Reset ESS | Draw, safety | Resets | Slots | Reset ESS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full loss | 146,273 | 99,791 | 10,249 | 44,666 | 49,331 | 48,674 | 10,149 | 40,578 |

Each row holds the collected batches fixed. In the full-loss run, the recorded draw was unused. Comparing the two sets of columns in one row isolates which data survive selection. Changing the reduction during training can also change every future rollout.

## Initial scores and support

The high set includes 1,639 of the 16,384 worker-specific slots, determined by the frozen safety score within each task. The same partition is applied to ordinary. The four percentages for starts and steps are shares assigned to the high set. The final percentage gives that set’s share of safety loss coefficients per pass.

| Run | Starts | Weighted starts | Steps | Weighted steps | Safety coefficient share |
|---|---:|---:|---:|---:|---:|
| Ordinary | 10.01% | 10.01% | 12.57% | 12.57% | 23.88% |
| Full loss | 20.00% | 10.00% | 56.65% | 12.51% | 20.49% |

| Run | Set | Available slots | Safety collected | Safety used | Resets used | Slots used | Slots gained | Slots lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | High | 1,639 | 16,162 | 16,162 | 16,162 | 1,513 | — | — |
| Ordinary | Other | 14,745 | 51,507 | 51,507 | 51,507 | 9,831 | — | — |
| Full loss | High | 1,639 | 104,005 | 104,005 | 64,297 | 1,584 | 106 | 35 |
| Full loss | Other | 14,745 | 42,268 | 42,268 | 35,494 | 8,665 | 817 | 1,983 |

Gains and losses count slots with at least one safety failure entering PPO relative to ordinary at the same budget. A lost slot may still appear in training with a success. At 1,000 updates full loss covers 923 safety slots missing from ordinary, while missing 2,018 ordinary safety slots. Many new paths start in the high set. Among other starts, the number of safety resets reaching PPO falls from 51,507 to 35,494.

### Task breakdown at equal simulator steps

Each reset column splits the number of original starts with a safety failure in PPO into **high / other**. Slot counts combine both groups. The comparison covers 1,000 updates per arm.

| Task | Ordinary resets | Full loss resets | Ordinary slots | Full loss slots |
|---|---:|---:|---:|---:|
| Large gear | 4,224 / 8,437 | 14,405 / 6,154 | 1,843 | 1,602 |
| 16 mm peg | 2,062 / 6,946 | 9,017 / 4,714 | 2,176 | 1,928 |
| 12 mm peg | 2,089 / 6,173 | 9,381 / 4,231 | 2,276 | 2,052 |
| 8 mm rod | 1,779 / 6,244 | 7,724 / 4,242 | 2,263 | 1,931 |
| RJ45 | 6,008 / 23,707 | 23,770 / 16,153 | 2,786 | 2,736 |

Full loss represents more high-scoring safety resets and fewer other safety resets in every task. RJ45 accounts for only 50 of the net decrease of 1,095 slots. Its high set already had a safety failure in all 336 slots during ordinary training. More failures from those slots mainly give additional paths from known initial conditions.

## Concentration

For each cause, sum the per-pass coefficients within an individual terminal, a reset or a slot. For group sums c, the effective sample size (ESS) below is (Σ c)² / Σ c², rounded to the nearest integer. An ESS is a concentration statistic. It does not account for covariance, return magnitude, clipping or the direction of a gradient.

| Run | Failure terminals | Resets | Slots | Safety terminals | Safety resets | Safety slots |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 77,404 | 77,404 | 2,722 | 67,669 | 67,669 | 2,800 |
| Full loss | 50,572 | 50,112 | 3,503 | 45,067 | 44,666 | 3,648 |

Full loss exposes more resets with safety failures than ordinary, but its coefficients concentrate on fewer resets. At the slot level its safety ESS increases despite a smaller number of covered slots. The coefficients are more evenly distributed across the slots that remain.

| Run | Terminal group | Safety collected | Used | Resets used | Coefficient sum | Share of sum | Share of reset squares |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full loss | Split | 102,923 | 102,923 | 56,441 | 9,562 | 10.95% | 1.92% |
| Full loss | Untouched | 12,800 | 12,800 | 12,800 | 10,339 | 11.84% | 5.72% |
| Full loss | Retained | 30,550 | 30,550 | 30,550 | 67,433 | 77.21% | 92.36% |

Split trajectories end with branch multiplier below one. Untouched trajectories have multiplier one. A retained low-scoring partner has multiplier two. Each reset belongs to just one group, so the squared sums at the reset level add across groups. In the full-loss run at 1,000 updates, the retained partners account for 92.36% of the sum of squared safety coefficients by reset. The [learner audit](COVERAGE.md) describes normalization.

### Collection weights before PPO

| Run | Weighted steps | Weighted failures | Failures / 10k weighted steps | Step ESS fraction | Safety mass | Safety terminal ESS | Reset ESS | Slot ESS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 262,144,000 | 77,404 | 2.953 | 100.000% | 67,669 | 67,669 | 67,669 | 2,800 |
| Full loss | 239,052,939 | 90,563 | 3.788 | 46.678% | 79,624 | 45,080 | 44,679 | 3,646 |

These weights multiply the reset ratio by the current branch multiplier. Their empirical sum can change as episodes end. The table uses those products before normalization or integer resampling. It is separate from the coefficient tables above. Neither set of counts is a validation success rate.

## How much did further splits reveal?

The [path and source audit](jointTiers.json) covers only resets that split. It traces the continuing source through every subsequent split. Each newly created copy starts its own path. Crediting safety failures first to the original, then to the first set of extra copies, then to all later copies gives a disjoint count of **new resets** with safety failures. The order is by ancestry. A copy may terminate before the corresponding source.

| Run | Path | Paths | Suffix steps | Safety terminals | New resets | Original succeeded | Resets in draw |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full loss | Original | 307,839 | 23,495,287 | 14,925 | 14,925 | 0 | 3,864 |
| Full loss | First copies | 964,565 | 77,168,995 | 55,592 | 30,755 | 30,413 | 4,325 |
| Full loss | Later copies | 510,855 | 41,191,504 | 32,406 | 10,761 | 10,577 | 698 |

The last two columns describe the resets newly credited to that row. “Original succeeded” counts cases where the continuing original path finished successfully. “Resets in draw” requires some safety failure from that reset to enter a single systematic draw. Full loss uses all rows and records this draw for comparison. Identical failure records can make reset matches ambiguous. When necessary, the table gives the minimum and maximum compatible counts using the [matching rule](TREE.md#distinct-paths-in-a-combined-run).

In the 1,000-update full-loss run, 10,761 resets had a safety failure **only on a path added at a later split**. Of those, 10,577 original paths succeeded, 165 timed out and 19 were still active. Full loss used the safety failures from all 10,761 resets. A draw on the same data represented 698. Splitting consumed lanes that could otherwise have produced new starts. This accounting cannot estimate the net effect of removing later splits.

Restricting the comparison to starts with all 350 actions available removes the last partial episodes without selecting on outcome. Each of the three middle counts credits a reset once.

| Run | Eligible split resets | Original | First copies needed | Later copies needed | Original succeeded among later group |
|---|---:|---:|---:|---:|---:|
| Full loss | 304,527 | 14,791 | 30,443 | 10,670 | 10,505 |

## What the scores selected

| Run | Splits | Further splits | Extra copies | Within-rollout cuts | Resets with success and failure | High starts | Weighted high starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full loss | 661,400 | 353,561 | 1,475,420 | 1,106,096 | 58,864 | 20.002% | 10.003% |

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

The pooled copy rate differs from the event average because the top band supplies more copies. Ancestor and descendant events may describe overlapping futures. Use the path table for disjoint counts and the conditional rates here to assess the ranking. Neither identifies how changing the inspection schedule would affect a new policy.

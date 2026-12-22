# Locating safety failures in time

On fixed trajectories, adding calibrated timing to the safety score reached 3 to 9 more safety failures in their last eight actions, at the same number of copies per task and tick. The gains came from two policies and two copy limits. With periodic checks at the top 1%, the two scores reached similar high-risk states but would replace very different low-score lanes. These findings motivate training tests. They do not establish a policy improvement.

![Safety failures covered within eight steps](timing53.png)

[中文图](timing53CN.png) · [Risk classifier](CAUSES.md) · [Earlier replay](COPY_ALLOCATION.md)

## What the timing score means

The frozen three-way classifier gives a safety score $c$. Its training labels still mark every step of a failed episode. A second network sees the same 294 observation features before the action. Among episodes ending in safety failure it estimates $h$, the probability of failure within the next eight actions including the current one.

Compare three ranking scores, $c$, $c(1+7h)/8$ and $ch$. The middle score retains one eighth of the safety score when the timing estimate is zero. Repeat each ranking after separate monotone calibration of the two scores. All six use only observations available before drawing an action. None changes the action or reward.

The [timing network](safetyTiming53.json) used 8,650 safety failures from the existing training collection, with 63 draws per episode per epoch. On the 200 development failures, the first epoch had the best episode-weighted cross entropy (0.46172). The [two calibration curves](timingCalibration53.json) used the same development split and gave each eligible frame equal weight. The development, capped diagnostic and uncapped replay initial-state tables had no exact task-state matches. We added calibration after inspecting the uncalibrated diagnostic and froze it before the uncapped replay.

## Uncapped replay with equal copy counts

The two policies are the common start at 53,000 and the first round’s mean-branch policy at 54,000. Each runs without splitting on 2,560 lanes for 1,462 ticks with a 350-action horizon. The evaluation cohort contains every episode starting at ticks 352 through 1,112 inclusive. These starts have complete follow-up, including first-action failures, which are ineligible for splitting. The same diagnostic catalog is reused at both checkpoints.

At each tick from 352 onward, the [existing score rule](score_split.py) sets the number of extra copies in each task. Its cap is one quarter or one half of the fresh lanes, rounded down. The other rankings fill precisely those counts using successive priorities equal to the score divided by 1.5, 2.5, through 7.5. Only states after at least one action can receive a copy. The table counts all allocated copies, including those outside the fully followed cohort. The final columns check the largest absolute error when recomputing the recorded GPU scores on CPU. The prespecified tolerance is 0.002.

| Policy | Cap | Starts | Safety failures | On action 1 | Copies | Safety error | Timing error |
|---|---:|---:|---:|---:|---:|---:|---:|
| 53k | 25.00% | 31,184 | 422 | 34 | 9,136 | 0.001757 | 0.001154 |
| 53k | 50.00% | 31,184 | 422 | 34 | 20,371 | 0.001757 | 0.001154 |
| 54k | 25.00% | 34,365 | 329 | 37 | 10,273 | 0.001723 | 0.001459 |
| 54k | 50.00% | 34,365 | 329 | 37 | 22,488 | 0.001723 | 0.001459 |

The following counts refer to the fully followed cohort. A source frame counts once even when granted several copies. The all-starts column counts distinct episodes receiving any copies. Ever, 1–8, 2–8 and 1 count distinct safety failures reached at those leads. A terminal hit and an earlier hit may occur in the same episode. Gained and lost refer to the 1–8 window relative to safety alone.

| Policy | Cap | Ranking | Frames | All starts | Ever | 1–8 | 2–8 | 1 | Gained | Lost |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 53k | 25.00% | Safety | 5,273 | 1,526 | 90 | 64 | 51 | 40 | 0 | 0 |
| 53k | 25.00% | Soft timing | 5,103 | 1,546 | 97 | 70 | 58 | 42 | 12 | 6 |
| 53k | 25.00% | Product | 5,083 | 1,556 | 96 | 70 | 58 | 42 | 14 | 8 |
| 53k | 25.00% | Calibrated safety | 5,437 | 1,566 | 91 | 64 | 51 | 40 | 0 | 0 |
| 53k | 25.00% | Calibrated soft timing | 5,218 | 1,621 | 95 | 70 | 59 | 40 | 15 | 9 |
| 53k | 25.00% | Calibrated product | 5,169 | 1,648 | 95 | 72 | 60 | 41 | 18 | 10 |
| 53k | 50.00% | Safety | 9,462 | 2,221 | 115 | 83 | 69 | 53 | 0 | 0 |
| 53k | 50.00% | Soft timing | 8,791 | 2,149 | 108 | 83 | 73 | 52 | 7 | 7 |
| 53k | 50.00% | Product | 8,669 | 2,134 | 110 | 86 | 76 | 54 | 10 | 7 |
| 53k | 50.00% | Calibrated safety | 10,246 | 2,385 | 120 | 85 | 71 | 54 | 2 | 0 |
| 53k | 50.00% | Calibrated soft timing | 9,292 | 2,312 | 118 | 92 | 83 | 51 | 16 | 7 |
| 53k | 50.00% | Calibrated product | 8,988 | 2,300 | 115 | 90 | 80 | 54 | 17 | 10 |
| 54k | 25.00% | Safety | 5,746 | 1,679 | 74 | 61 | 52 | 36 | 0 | 0 |
| 54k | 25.00% | Soft timing | 5,501 | 1,728 | 75 | 59 | 48 | 40 | 9 | 11 |
| 54k | 25.00% | Product | 5,450 | 1,746 | 75 | 59 | 48 | 40 | 9 | 11 |
| 54k | 25.00% | Calibrated safety | 5,952 | 1,737 | 75 | 62 | 51 | 37 | 1 | 0 |
| 54k | 25.00% | Calibrated soft timing | 5,665 | 1,820 | 83 | 64 | 52 | 44 | 14 | 11 |
| 54k | 25.00% | Calibrated product | 5,566 | 1,848 | 83 | 65 | 51 | 42 | 15 | 11 |
| 54k | 50.00% | Safety | 10,012 | 2,426 | 99 | 82 | 70 | 52 | 0 | 0 |
| 54k | 50.00% | Soft timing | 9,223 | 2,376 | 107 | 88 | 70 | 58 | 11 | 5 |
| 54k | 50.00% | Product | 9,034 | 2,357 | 105 | 86 | 68 | 56 | 11 | 7 |
| 54k | 50.00% | Calibrated safety | 10,865 | 2,594 | 103 | 85 | 71 | 54 | 3 | 0 |
| 54k | 50.00% | Calibrated soft timing | 9,844 | 2,539 | 110 | 86 | 68 | 59 | 14 | 10 |
| 54k | 50.00% | Calibrated product | 9,475 | 2,543 | 110 | 89 | 71 | 57 | 16 | 9 |

At 53,000, the calibrated product reached 72 of 422 safety failures in the last eight actions with the smaller copy budget, up from 64. The corresponding change at 54,000 was 61 to 65 of 329. Some gains came on the very last action. At 54,000 the earlier window of two through eight actions changed from 52 to 51 at the smaller budget, and from 70 to 71 at the larger one. The two policies give different evidence about earlier warning.

These are hypothetical allocations on unmodified trajectories. Downstream changes in states, free lanes and repeated branches are absent. Matching copy counts does not match the number of future steps a real branch will use. The replay measures coverage only. It provides no estimate of a change in policy success.

## Periodic inspection at both ends of the ranking

On the same natural streams, replay the [periodic rule](light_split.py) with unit weights at 96 ticks spaced eight actions apart from 352 to 1,112. Rank the eligible lanes separately within each task. For a denominator $q$ of 100 or 50, take $\lfloor n/q\rfloor$ sources. The highest $\lfloor n/(4q)\rfloor$ get three extra copies each and the rest get one. Safety uses the original score. Soft and Product use the two calibrated scores. The same ranking picks both sources and low-score candidates. All percentages below measure overlap relative to the size of one allocation, which is identical for the two rankings at each task and tick.

Shared sources count distinct lane and tick pairs. Shared copies sum the smaller of the two extra-copy counts on each such pair. Pool measures common low-score candidates. Each extra copy replaces one candidate drawn uniformly from its quartet. Draw uses shared random numbers with CPU seed 820066. Mean is the exact expected overlap with shared randomness. A common candidate contributes 1/4 if its quartet index and position agree, zero for a different position in the same draw, or 1/16 across independent draws.

| Policy | Top | Scores | Sources | Copies | Shared sources | Shared copies | Pool | Draw | Mean |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 53k | 1.0% | Safety / Soft | 2,148 | 2,920 | 69.3% | 66.6% | 62.2% | 18.7% | 19.5% |
| 53k | 1.0% | Safety / Product | 2,148 | 2,920 | 61.8% | 59.2% | 12.7% | 3.9% | 3.1% |
| 53k | 1.0% | Soft / Product | 2,148 | 2,920 | 89.9% | 90.0% | 20.6% | 4.8% | 5.1% |
| 53k | 2.0% | Safety / Soft | 4,608 | 6,532 | 70.6% | 69.2% | 68.5% | 18.7% | 19.2% |
| 53k | 2.0% | Safety / Product | 4,608 | 6,532 | 60.5% | 60.1% | 19.9% | 5.3% | 5.0% |
| 53k | 2.0% | Soft / Product | 4,608 | 6,532 | 87.4% | 88.3% | 32.0% | 8.2% | 8.0% |
| 54k | 1.0% | Safety / Soft | 2,148 | 2,926 | 69.9% | 67.2% | 61.9% | 19.0% | 18.8% |
| 54k | 1.0% | Safety / Product | 2,148 | 2,926 | 60.5% | 58.6% | 12.6% | 3.1% | 3.1% |
| 54k | 1.0% | Soft / Product | 2,148 | 2,926 | 89.1% | 89.5% | 20.3% | 5.2% | 4.9% |
| 54k | 2.0% | Safety / Soft | 4,596 | 6,526 | 70.8% | 69.7% | 69.3% | 19.1% | 19.1% |
| 54k | 2.0% | Safety / Product | 4,596 | 6,526 | 60.5% | 60.1% | 21.5% | 5.0% | 5.3% |
| 54k | 2.0% | Soft / Product | 4,596 | 6,526 | 87.7% | 88.2% | 32.6% | 7.6% | 8.1% |

The next table counts selected frames and distinct starts from the complete cohort only. Timeout counts distinct selected episodes ending in timeout alone. The last four columns count safety failures with at least one selected frame in the indicated window. The periodic replay stops inspecting at tick 1,112 even if an episode continues. The actual trainer has 4,096 lanes per worker, compared with 2,560 here, and the first split changes which lanes are eligible later.

| Policy | Top | Scores | Frames | Starts | Timeout | Ever | 1–8 | 2–8 | 1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 53k | 1.0% | Safety | 2,077 | 1,516 | 26 | 80 | 49 | 37 | 12 |
| 53k | 1.0% | Soft | 2,092 | 1,553 | 19 | 81 | 56 | 44 | 12 |
| 53k | 1.0% | Product | 2,089 | 1,587 | 18 | 78 | 54 | 42 | 12 |
| 53k | 2.0% | Safety | 4,446 | 2,872 | 45 | 109 | 69 | 56 | 13 |
| 53k | 2.0% | Soft | 4,460 | 2,940 | 31 | 106 | 77 | 64 | 13 |
| 53k | 2.0% | Product | 4,445 | 3,047 | 29 | 107 | 79 | 66 | 13 |
| 54k | 1.0% | Safety | 2,048 | 1,533 | 26 | 47 | 31 | 26 | 5 |
| 54k | 1.0% | Soft | 2,069 | 1,585 | 21 | 60 | 39 | 32 | 7 |
| 54k | 1.0% | Product | 2,077 | 1,620 | 20 | 59 | 40 | 33 | 7 |
| 54k | 2.0% | Safety | 4,379 | 2,919 | 47 | 96 | 60 | 52 | 8 |
| 54k | 2.0% | Soft | 4,406 | 3,015 | 38 | 98 | 64 | 54 | 10 |
| 54k | 2.0% | Product | 4,422 | 3,131 | 33 | 93 | 59 | 50 | 9 |

[Replay and expected overlap](timing_periodic.py) · [53k](timingPeriodic53000.json) · [54k](timingPeriodic54000.json)

The coverage gain depends on the selected fraction. With 1% and a lead of two through eight actions, Soft increased coverage from 37 to 44 at 53,000 and from 26 to 32 at 54,000. With 2% at 54,000, Product covered fewer failures than Safety, 59 versus 60 for the full eight actions and 50 versus 52 excluding the last action. At 1%, Soft and Product shared 89–90% of sources at both checkpoints, and only about 20% of the replacement pool. With common random numbers, the expected overlap of actually replaced lanes was about 5%. A comparison that changes both ends of the ranking would test the full allocation rule. It would not isolate which source ranking works best.

## Do copies of the same state end differently?

A separate [archive of simulated continuations](DRIFT.md) allows a check on actual outcomes. It contains 18,703, 18,767 and 18,565 distinct pre-action frames for policies 53k, 54k and 59k. The last two are successive checkpoints of the same method, with a restart at 54k. The earlier collection deliberately oversampled high-risk states. These figures describe only the recorded pool.

Rank distinct frames within each of the 480 task and inspection-time combinations. Retain the top quarter or half, rounding up. These fractions refer to frames in the archive. The percentages in the figure above instead limit extra copies as a fraction of newly reset lanes.

For each source with $n$ continuations and $F$ failures, the fraction of unordered pairs with one success and one failure is $2F(n-F)/(n(n-1))$. Give every selected source equal weight by counting one uniformly drawn pair per source in expectation. Its expected length is twice the mean continuation length. Divide the sum of fractions by the sum of expected lengths and multiply by 10,000 for mixed pairs per 10,000 steps. Each pair can contribute zero, one or two failures.

On the top half of recorded frames, the calibrated product finds more safety failures per step at all three checkpoints, but the chance of a mixed outcome per pair falls at all three. At 53k, a shorter continuation explains how the mixed-pair rate per step can rise while the per-pair probability falls. At 59k, fewer timeouts outweigh the rise in safety failures. A mixed outcome does not establish which transitions help PPO.

| Policy | Kept | Score | Frames | Mixed pairs | Steps per pair | Mixed per 10k | Change per 10k [95%] | Safety per 10k | Timeout per 10k | All failures per 10k |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 53k | 25% | Safety | 4868 | 7.35% | 171.0 | 4.30 | Reference | 4.75 | 4.33 | 9.08 |
| 53k | 25% | Calibrated soft timing | 4868 | 7.17% | 165.4 | 4.34 | +0.04 [-0.18, +0.27] | 4.80 | 4.18 | 8.98 |
| 53k | 25% | Calibrated product | 4868 | 6.94% | 156.3 | 4.44 | +0.14 [-0.15, +0.45] | 4.89 | 4.14 | 9.03 |
| 53k | 50% | Safety | 9475 | 5.86% | 163.9 | 3.57 | Reference | 3.60 | 3.95 | 7.55 |
| 53k | 50% | Calibrated soft timing | 9475 | 5.84% | 155.7 | 3.75 | +0.17 [+0.06, +0.28] | 3.83 | 3.99 | 7.83 |
| 53k | 50% | Calibrated product | 9475 | 5.69% | 141.8 | 4.01 | +0.44 [+0.25, +0.63] | 4.13 | 4.05 | 8.18 |
| 54k | 25% | Safety | 4875 | 5.61% | 159.9 | 3.51 | Reference | 3.57 | 5.69 | 9.26 |
| 54k | 25% | Calibrated soft timing | 4875 | 5.83% | 155.9 | 3.74 | +0.23 [+0.01, +0.45] | 3.79 | 5.52 | 9.31 |
| 54k | 25% | Calibrated product | 4875 | 5.46% | 149.6 | 3.65 | +0.14 [-0.15, +0.42] | 3.79 | 5.58 | 9.37 |
| 54k | 50% | Safety | 9501 | 4.68% | 154.3 | 3.03 | Reference | 2.74 | 5.63 | 8.37 |
| 54k | 50% | Calibrated soft timing | 9501 | 4.56% | 146.4 | 3.12 | +0.08 [-0.03, +0.18] | 2.89 | 5.64 | 8.52 |
| 54k | 50% | Calibrated product | 9501 | 4.26% | 134.3 | 3.18 | +0.14 [-0.03, +0.31] | 3.00 | 5.81 | 8.82 |
| 59k | 25% | Safety | 4817 | 10.04% | 202.4 | 4.96 | Reference | 4.39 | 16.24 | 20.63 |
| 59k | 25% | Calibrated soft timing | 4817 | 9.08% | 189.4 | 4.79 | -0.16 [-0.41, +0.09] | 4.63 | 14.58 | 19.22 |
| 59k | 25% | Calibrated product | 4817 | 7.60% | 169.1 | 4.49 | -0.47 [-0.87, -0.05] | 4.51 | 11.17 | 15.68 |
| 59k | 50% | Safety | 9402 | 8.98% | 192.3 | 4.67 | Reference | 3.37 | 14.87 | 18.24 |
| 59k | 50% | Calibrated soft timing | 9402 | 8.45% | 182.8 | 4.62 | -0.04 [-0.17, +0.08] | 3.50 | 15.51 | 19.01 |
| 59k | 50% | Calibrated product | 9402 | 6.90% | 157.3 | 4.39 | -0.28 [-0.54, -0.03] | 3.84 | 12.82 | 16.66 |

Intervals use 2,000 paired resamples of initial-state slots, holding each selection fixed. They omit training variability and the variability of the source collection. The [complete table](continuationPairs53.json) includes six scores, each task and raw counts before averaging by source. See the [pair calculation](continuation_pairs.py).

## Can the last action still change the outcome?

Use the same archive as the preceding analysis. Select saved states where the original trajectory ended in a safety failure on the next action. Group duplicate tickets by tick and lane. Count a completion only if it is clean. Some states have many more continuations than others, so the final column averages the success fraction of each source frame with equal weight.

| Policy | Frames | Slots | Runs | Immediate safety failure | Later safety failure | Timeout only | Clean | Frames with any clean run | Mean clean rate by frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 53k | 21 | 20 | 448 | 287 | 32 | 1 | 128 | 17 | 40.4% |
| 54k | 10 | 10 | 200 | 164 | 1 | 0 | 35 | 6 | 29.1% |
| 59k | 18 | 17 | 192 | 124 | 10 | 2 | 56 | 10 | 30.7% |

An original failure on the next action does not make every continuation fail. These are small, selected samples with different numbers of runs per source. They cannot measure a general recovery probability or the effect of additional PPO training. [Calculation](last_action.py) · [Task counts](lastAction53.json)

## Calibration on eligible frames

The safety and joint rows use all eligible frames. The conditional timing rows use only eligible frames of safety failures. A lower Brier score means a smaller mean squared probability error.

| Data | Score | Frames | Observed | Raw mean | Adjusted mean | Raw Brier | Adjusted Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| 53k capped | Safety | 1,281,380 | 1.08% | 1.32% | 0.79% | 0.01080 | 0.01052 |
| 53k capped | Time given safety failure | 13,778 | 12.33% | 24.61% | 13.10% | 0.11549 | 0.08759 |
| 53k capped | Joint | 1,281,380 | 0.13% | 0.36% | 0.11% | 0.00153 | 0.00132 |
| 53k uncapped | Safety | 1,914,244 | 1.01% | 1.25% | 0.77% | 0.01015 | 0.00986 |
| 53k uncapped | Time given safety failure | 19,246 | 14.96% | 21.29% | 11.52% | 0.11859 | 0.10622 |
| 53k uncapped | Joint | 1,914,244 | 0.15% | 0.33% | 0.10% | 0.00164 | 0.00149 |
| 54k uncapped | Safety | 1,916,598 | 0.54% | 1.27% | 0.77% | 0.00583 | 0.00538 |
| 54k uncapped | Time given safety failure | 10,385 | 18.84% | 24.97% | 13.88% | 0.12733 | 0.11961 |
| 54k uncapped | Joint | 1,916,598 | 0.10% | 0.34% | 0.10% | 0.00117 | 0.00101 |

## Capped diagnostic on the original 20,480 episodes

The 0.9 cap and 375-action horizon differ from the uncapped replay. The probe ranks all eligible frames within task at each listed fraction, regardless of clock. There were 249 safety failures in total. The frame column counts selected frames in the last eight actions of safety failures. The remaining columns count episodes. Both means the episode had a selection at lead 1 and at least one selection at lead 2 through 8.

| Fraction | Ranking | Frames | 1–8 | 2–8 | 1 | Both | Gained | Lost |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.25% | Safety | 96 | 34 | 28 | 19 | 13 | 0 | 0 |
| 0.25% | Soft timing | 90 | 35 | 29 | 20 | 14 | 5 | 4 |
| 0.25% | Product | 90 | 34 | 28 | 20 | 14 | 4 | 4 |
| 0.25% | Calibrated safety | 96 | 34 | 28 | 19 | 13 | 0 | 0 |
| 0.25% | Calibrated soft timing | 81 | 28 | 23 | 18 | 13 | 1 | 7 |
| 0.25% | Calibrated product | 81 | 29 | 24 | 18 | 13 | 2 | 7 |
| 1.00% | Safety | 236 | 68 | 61 | 44 | 37 | 0 | 0 |
| 1.00% | Soft timing | 264 | 68 | 57 | 51 | 40 | 5 | 5 |
| 1.00% | Product | 259 | 69 | 57 | 50 | 38 | 6 | 5 |
| 1.00% | Calibrated safety | 236 | 68 | 61 | 44 | 37 | 0 | 0 |
| 1.00% | Calibrated soft timing | 249 | 69 | 57 | 48 | 36 | 7 | 6 |
| 1.00% | Calibrated product | 239 | 68 | 58 | 45 | 35 | 9 | 9 |
| 5.00% | Safety | 543 | 112 | 100 | 82 | 70 | 0 | 0 |
| 5.00% | Soft timing | 613 | 125 | 113 | 93 | 81 | 14 | 1 |
| 5.00% | Product | 613 | 132 | 121 | 90 | 79 | 26 | 6 |
| 5.00% | Calibrated safety | 543 | 112 | 100 | 82 | 70 | 0 | 0 |
| 5.00% | Calibrated soft timing | 613 | 134 | 123 | 92 | 81 | 24 | 2 |
| 5.00% | Calibrated product | 604 | 138 | 127 | 87 | 76 | 35 | 9 |

## Audit files

[Training](safety_timing.py) · [Capped scores](timingDiagnostic53.json) · [Adjusted scores](timingFixeddiag.json) · [Episode counts](timingUnits53.json) · [Calibration](timing_calibration.py)

[Recorded stream](timing_stream.py) · [Allocation and coverage](timing_report.py) · [53k raw](timingFlow53000.json) · [53k adjusted](timingFixed53000.json) · [54k raw](timingFlow54000.json) · [54k adjusted](timingFixed54000.json) · [Plot](timing_plot.py)

# Testing changes to risk resampling

We vary how environments are sampled during PPO continuation. We keep the original reward, zero entropy bonus, uncapped training, and the same policy and optimizer at update 53,000. Each run uses two workers, 4,096 environments per worker and 32 actions per update. The endpoint after 1,000 updates represents 262,144,000 actions. We compare candidates to ordinary PPO on their own host, using the [parallel host reference](parallelStudy.json) or the [original host reference](historyScreen.json) as specified in each screen, using matched initial catalogs, reset material and initial observations. No candidate sees alternative actions when selecting a state to copy.

## How to read the results

The development table uses 4,096 trials per task with an action limit of 0.9 and a 15-second horizon. Clean success requires assembly without a safety failure. Wins and losses count trials on which the two policies disagree. Intervals use paired resampling of initial slots within task. They exclude training variation.

Each group of four has a fixed order and a single nomination. We advance only the highest positive difference in five-task mean success. Ties go to the earliest entry. A nomination is exploratory. We then train two new pairs and use four new evaluation tables. The [independent check](slate_confirm.py) requires a positive difference in both pairs and a positive lower endpoint of the pooled 95% interval. We report every screen and replication. These intervals are per comparison and do not adjust for the number of methods explored.

The training tables count raw failures, including repeated failures from the same start. Root ESS measures the concentration of failure weights after summing normalized loss coefficients within an episode start. The arm standard deviation averages the seven learned joint scales at the endpoint. These diagnostics never determine selection.

## Screening branch capacity and advantage sampling

The first three rows after the control change how many of the newly reset environments can be used for copies, or how to prioritize requests. For a leaf reached through successive splits, D is the product of actual fan counts on its path. Dividing safety risk by D changes both requested fan and queue order. Each leaf still receives its original root weight divided by D. The unmodified 50% version appears in the [first parallel screen](PARALLEL.md). The [original protocol](VARIANTS.md) records the tie order and designs before evaluation. The last method uses the root mean square of raw advantages observed at a starting slot to set the next reset probabilities. It uses no online action selection.

The first RMS pilot stopped at action 1,952 because the first update tried to mutate an inference tensor outside inference mode. We retained the failed log and repeated the pilot from scratch after fixing the context and testing the boundary. All three split pilots ran 36 updates and the corrected RMS pilot ran 128. None contributes to the scores.

We [locked Risk / D, 25% capacity](choiceWave4.json) for two independent training pairs. It gained 26 successes on the development table.

![Success and paired change on the development table](variantStudy.png)

[中文图](variantStudyCN.png)

| Policy | Successes | Five-task mean | Safety | Timeout | Won | Lost | Δ pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start at 53k | 20,206 | 98.662% | 214 | 60 | — | — | — |
| Ordinary PPO | 20,254 | 98.896% | 162 | 64 | — | — | — |
| Risk, 25% capacity | 20,232 | 98.789% | 189 | 59 | 173 | 195 | −0.107 [−0.313, +0.087] |
| Risk / D, 50% capacity | 20,279 | 99.019% | 150 | 51 | 176 | 151 | +0.122 [−0.058, +0.307] |
| Risk / D, 25% capacity | 20,280 | 99.023% | 151 | 49 | 178 | 152 | +0.127 [−0.059, +0.309] |
| Advantage RMS | 20,263 | 98.940% | 153 | 64 | 175 | 166 | +0.044 [−0.144, +0.236] |

| Policy | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|
| Start at 53k | 98.560% | 99.219% | 99.219% | 99.438% | 96.875% |
| Ordinary PPO | 98.315% | 99.219% | 99.365% | 99.561% | 98.022% |
| Risk, 25% capacity | 98.218% | 99.121% | 99.194% | 99.585% | 97.827% |
| Risk / D, 50% capacity | 98.633% | 99.194% | 99.463% | 99.341% | 98.462% |
| Risk / D, 25% capacity | 98.486% | 99.268% | 99.438% | 99.609% | 98.315% |
| Advantage RMS | 98.340% | 99.072% | 99.219% | 99.683% | 98.389% |

The two settings that divide risk by D finished one success apart. With 25% capacity the net changes across the five tasks were +7, +2, +3, +2 and +12. Of the 26 additional clean successes, 16 came from the balance of timeout-to-success and success-to-timeout transitions. The remaining 10 came from safety transitions. These counts describe this pair of trained policies. Every development interval includes zero.

| Training run | Completions | Failures | Safety | Timeout | Root ESS | Mean arm SD | Model SHA prefix |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary PPO | 4,562,800 | 51,241 | 39,402 | 11,839 | 51,241 | 0.2987 | 2695df90 |
| Risk, 25% capacity | 4,234,116 | 117,881 | 92,341 | 25,540 | 43,811 | 0.3083 | 2fb59d5b |
| Risk / D, 50% capacity | 4,219,713 | 86,961 | 69,894 | 17,067 | 41,480 | 0.3055 | a9dbc1ea |
| Risk / D, 25% capacity | 4,310,059 | 78,922 | 62,944 | 15,978 | 45,550 | 0.3028 | 46f10c6e |
| Advantage RMS | 4,586,830 | 63,636 | 51,993 | 11,643 | 57,051 | 0.2988 | 73f1da85 |

<details>

<summary>How outcomes changed on paired trials</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Risk, 25% capacity | 20 | 36 | 103 | 110 | 50 | 49 | 1 | 5 | -22 | −0.15 |
| Risk / D, 50% capacity | 21 | 23 | 103 | 88 | 52 | 40 | 1 | 2 | 25 | 0.34 |
| Risk / D, 25% capacity | 23 | 15 | 102 | 100 | 53 | 37 | 2 | 1 | 26 | 0.03 |
| Advantage RMS | 17 | 22 | 104 | 89 | 54 | 55 | 1 | 2 | 9 | −0.03 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](variantStudyOutcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

[Pilot checks](variantsPilot.json) · [Matched development results](variantStudy.json) · [Audit code](variant_study.py)

## What the extra copies cost

[Copy allocation and held-out results by starting condition on RJ45](COPY_ALLOCATION.md)

Each split can replace some newly opened lanes within a task. The cap is 50% or 25%, rounded down at each decision. Risk / D divides the score by the product D of the split factors on the current path. The first row comes from the original host. Rows two through five share the second host’s training seed and ordinary reference. The last two rows sum two fresh pairs each, with different training seeds between rules.

With the same screen seed on the second host, the 25% cap and division by D together reduced the RJ45 share of steps on copies from 54.82% to 25.76%. Their share of the loss weight rose from 9.24% to 11.90%. The run retained 74.52% of the ordinary group's fully closed starts, up from 44.63%. The corresponding shares for the independent pairs were 54.69% vs 26.14% of steps, 9.00% vs 11.93% of loss weight and 44.91% vs 73.70% of closed starts. The two rules used different seeds in those pairs. These counts describe allocation. The matched evaluation measures policy performance.

### All tasks pooled

| Sampling rule | Openings used | Capacity used | Steps on copies | Loss weight on copies | Closed starts vs PPO | Failures on copies | Mean copy coefficient |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original host, risk 50% | 43.75% | 91.46% | 51.41% | 7.92% | 48.07% | 79.30% | 0.154 |
| Risk 50% | 43.60% | 91.12% | 51.35% | 7.85% | 48.21% | 79.87% | 0.153 |
| Risk 25% | 21.92% | 99.09% | 27.64% | 4.08% | 72.46% | 65.98% | 0.148 |
| Risk / D 50% | 23.51% | 48.97% | 29.39% | 10.76% | 70.74% | 58.84% | 0.366 |
| Risk / D 25% | 17.44% | 78.67% | 22.33% | 8.52% | 77.99% | 50.96% | 0.381 |
| Risk 50%, new pairs | 43.92% | 91.74% | 51.43% | 7.74% | 48.29% | 80.28% | 0.150 |
| Risk / D 25%, new pairs | 17.65% | 79.64% | 22.35% | 8.49% | 77.12% | 51.99% | 0.380 |

### RJ45

| Sampling rule | Openings used | Capacity used | Steps on copies | Loss weight on copies | Closed starts vs PPO | Failures on copies | Mean copy coefficient |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original host, risk 50% | 47.78% | 99.87% | 54.76% | 9.37% | 44.65% | 80.43% | 0.171 |
| Risk 50% | 47.81% | 99.91% | 54.82% | 9.24% | 44.63% | 79.41% | 0.168 |
| Risk 25% | 22.11% | 100.00% | 27.81% | 4.22% | 72.32% | 65.03% | 0.152 |
| Risk / D 50% | 29.08% | 60.57% | 34.24% | 15.99% | 65.62% | 57.31% | 0.467 |
| Risk / D 25% | 21.15% | 95.40% | 25.76% | 11.90% | 74.52% | 47.56% | 0.461 |
| Risk 50%, new pairs | 47.83% | 99.91% | 54.69% | 9.00% | 44.91% | 79.63% | 0.164 |
| Risk / D 25%, new pairs | 21.31% | 96.08% | 26.14% | 11.93% | 73.70% | 47.96% | 0.453 |

The [reconstruction](copy_traffic.py) follows each physical lane from birth to termination or cutoff. Steps after a split on the original lane stay with the original. A new copy is identified by its recorded start and ancestry even if it later occupies its ancestor’s lane. Openings include the initial batch. Capacity counts only places eligible for copies. Loss weight is the sum of the actual normalized sample coefficients across 32-step rollouts. The last column divides the sum on copies by copy steps. These coefficients alone do not measure the magnitude of a gradient.

A start closes when all its descendants finish by the cutoff. The comparison divides this count by completed episodes on the matched ordinary run. It counts separate visits to the same initial state separately. Failures on copies are a share of the training failures in that row. Only the final equal-task success rate determines whether a method advances.

#### Risk 50%, new pairs

| Task | Openings used | Capacity used | Steps on copies | Loss weight on copies | Closed starts vs PPO | Failures on copies | Mean copy coefficient |
|---|---:|---:|---:|---:|---:|---:|---:|
| Large gear | 44.91% | 93.81% | 56.41% | 9.13% | 47.44% | 86.69% | 0.147 |
| Peg 16 mm | 44.04% | 91.99% | 51.45% | 7.66% | 48.18% | 77.46% | 0.148 |
| Peg 12 mm | 41.15% | 85.96% | 47.44% | 6.36% | 50.68% | 70.69% | 0.138 |
| Round peg 8 mm | 41.67% | 87.03% | 46.95% | 6.47% | 50.24% | 77.05% | 0.144 |
| RJ45 | 47.83% | 99.91% | 54.69% | 9.00% | 44.91% | 79.63% | 0.164 |

#### Risk / D 25%, new pairs

| Task | Openings used | Capacity used | Steps on copies | Loss weight on copies | Closed starts vs PPO | Failures on copies | Mean copy coefficient |
|---|---:|---:|---:|---:|---:|---:|---:|
| Large gear | 19.86% | 89.59% | 26.71% | 9.84% | 75.05% | 62.62% | 0.357 |
| Peg 16 mm | 17.13% | 77.27% | 21.75% | 7.58% | 77.63% | 46.87% | 0.349 |
| Peg 12 mm | 14.12% | 63.68% | 17.79% | 5.72% | 80.43% | 37.78% | 0.326 |
| Round peg 8 mm | 15.86% | 71.58% | 19.18% | 6.28% | 78.82% | 58.40% | 0.333 |
| RJ45 | 21.31% | 96.08% | 26.14% | 11.93% | 73.70% | 47.96% | 0.453 |

### Records by worker seeds

- Original host, risk 50% [66–67](copyScore66.json)
- Risk 50% [66–67](copyHostScore66.json)
- Risk 25% [66–67](copyHostQuarter66.json)
- Risk / D 50% [66–67](copyHostMass66.json)
- Risk / D 25% [66–67](copyHostThin66.json)
- Risk 50%, new pairs [78–79](copyScore78.json), [80–81](copyScore80.json)
- Risk / D 25%, new pairs [82–83](copyHostThin82.json), [84–85](copyHostThin84.json)

## Independent replication of the selected variant (Risk / D, 25% capacity)

Did not meet both predeclared criteria. One pair lost a single success and the other gained 28 in 81,920 trials per pair. The pooled gain was 0.016 percentage points with a paired interval from −0.051 to +0.086. Leaving out table 2454200 changes the sign of the estimate.

The [locked plan](choiceWave4.json) used new training seeds and four new evaluation tables. The 32,768 training and 32,768 test slots were mutually disjoint and had no exact task-state matches in the 64 reference tables. The [replication report](confirmVariants52.json) records each table, both paired launches, the model hashes and all 20 evaluation logs by digest.

![New pairs and pooled change](confirmVariants52.png)

[中文图](confirmVariants52CN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 80,891 | 98.744% | 798 | 231 | 67,867 | 80,863 |
| 82/83 Ordinary, entropy zero | 81,060 | 98.950% | 622 | 238 | 71,867 | 81,040 |
| 82/83 Risk / D, 25% capacity | 81,059 | 98.949% | 609 | 252 | 71,913 | 81,044 |
| 84/85 Ordinary, entropy zero | 81,070 | 98.962% | 627 | 223 | 71,915 | 81,049 |
| 84/85 Risk / D, 25% capacity | 81,098 | 98.997% | 583 | 239 | 71,898 | 81,071 |

Each row covers 81,920 trials. The early columns count clean completions by actions 100 and 350. The decision uses all 375 actions.

| Contrast | Change in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | -0.001 [-0.098, +0.097] | +0.018 | -0.079 | +0.067 | +0.079 | -0.092 |
| Pair 2 | +0.034 [-0.062, +0.135] | +0.140 | +0.012 | +0.171 | +0.092 | -0.244 |
| Equal average | +0.016 [-0.051, +0.086] | +0.079 | -0.034 | +0.119 | +0.085 | -0.168 |
| Method vs 53,000 | +0.229 [+0.140, +0.318] | -0.052 | +0.104 | +0.027 | +0.177 | +0.888 |
| Ordinary vs 53,000 | +0.212 [+0.123, +0.302] | -0.131 | +0.137 | -0.092 | +0.092 | +1.056 |

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Pair 1 | -0.092 [-0.380, +0.190] | +0.021 [-0.076, +0.124] |
| Pair 2 | -0.244 [-0.534, +0.056] | +0.104 [+0.007, +0.201] |
| Equal average | -0.168 [-0.365, +0.036] | +0.063 [-0.008, +0.134] |
| Method vs 53,000 | +0.888 [+0.608, +1.170] | +0.064 [-0.018, +0.149] |
| Ordinary vs 53,000 | +1.056 [+0.773, +1.335] | +0.002 [-0.086, +0.092] |

| Table | Pair 1 won | Lost | Net | Pair 2 won | Lost | Net | Mean pp omitting table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2454000 | 160 | 172 | -12 | 179 | 182 | -3 | +0.034 |
| 2454100 | 157 | 172 | -15 | 154 | 151 | 3 | +0.032 |
| 2454200 | 189 | 173 | 16 | 196 | 164 | 32 | -0.017 |
| 2454300 | 163 | 153 | 10 | 155 | 159 | -4 | +0.017 |

Changes in percentage points use the paired evaluations with equal weight for both pairs. Omitting a table is a sensitivity check only. The intervals describe variation in evaluation slots for these specific trained policies.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 82/83 Ordinary, entropy zero | 51,976 | 41,709 | 10,267 | 51,976 | 51,976 | 0.3005 | 14.691% |
| 82/83 Risk / D, 25% capacity | 80,455 | 64,962 | 15,493 | 56,126 | 44,134 | 0.3019 | 13.133% |
| 84/85 Ordinary, entropy zero | 50,486 | 39,875 | 10,611 | 50,486 | 50,486 | 0.3004 | 14.078% |
| 84/85 Risk / D, 25% capacity | 77,709 | 59,815 | 17,894 | 57,843 | 45,606 | 0.3057 | 12.680% |

### How much did the two training runs differ?

Each column of success counts uses the same 81,920 trials. The two runs per arm differ in both training random streams and initial-state catalogs. The separately selected run on workers 66/67 uses a different evaluation bank and is excluded here.

| Arm | 82/83 clean | 84/85 clean | Only second | Only first | Both fail | Second minus first, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 81,060 | 81,070 | 665 | 655 | 195 | +0.012 [−0.083, +0.109] |
| Method | 81,059 | 81,098 | 672 | 633 | 189 | +0.048 [−0.048, +0.143] |

The change in the method advantage between these two runs is +0.035 [−0.099, +0.173] percentage points. We computed both paired differences on each trial before drawing slots jointly. These intervals capture uncertainty in evaluation slots, conditional on the trained policies. Two training runs do not establish a general range for variation between seeds.

[Run comparison](confirmVariants52Pairs.json) from [training_pairs.py](training_pairs.py). Reproduce after scoring all trials.

    ./pyfast "$a/training_pairs.py" "$root" "$a/confirmVariants52.json" > confirmVariants52Pairs.json


<details>

<summary>Changes in individual outcomes</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair 1 | 110 | 84 | 381 | 394 | 178 | 192 | 4 | 4 | -1 | 0.16 |
| Pair 2 | 91 | 79 | 418 | 388 | 175 | 189 | 3 | 1 | 28 | 0.09 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](confirmVariants52Outcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

Across the two pairs we observed 57 fewer safety failures and 30 more pure timeouts. RJ45 lost 55 successes in total while the other four tasks gained 82. These descriptive results motivate testing whether allocating fewer copies to RJ45 helps the shared policy. They cannot predict the effect of changing the allocation. All four tables are retired from subsequent independent checks.

## Screening branch schedules

The original split schedule checks each task every eight actions and selects the top 1% of eligible lanes by safety risk. We varied either the period or the percentage. Within that fraction the first quarter can receive four branches. Remaining selected states receive two if there is room. We keep three of four low-risk lanes at random to free each new copy and average downstream returns at the branch point. All four methods passed 36-update pilots before scoring.

We [locked Top 2%](choiceWave5.json) for two independent training pairs. It gained 27 successes on the development table.

![Success and paired change on the development table](tuneStudy.png)

[中文图](tuneStudyCN.png)

| Policy | Successes | Five-task mean | Safety | Timeout | Won | Lost | Δ pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start at 53k | 20,206 | 98.662% | 214 | 60 | — | — | — |
| Ordinary PPO | 20,254 | 98.896% | 162 | 64 | — | — | — |
| Every 4 steps | 20,265 | 98.950% | 158 | 57 | 166 | 155 | +0.054 [−0.131, +0.232] |
| Every 16 steps | 20,246 | 98.857% | 172 | 62 | 168 | 176 | −0.039 [−0.230, +0.145] |
| Top 0.5% | 20,238 | 98.818% | 178 | 64 | 178 | 194 | −0.078 [−0.283, +0.123] |
| Top 2% | 20,281 | 99.028% | 157 | 42 | 185 | 158 | +0.132 [−0.062, +0.317] |

| Policy | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|
| Start at 53k | 98.560% | 99.219% | 99.219% | 99.438% | 96.875% |
| Ordinary PPO | 98.315% | 99.219% | 99.365% | 99.561% | 98.022% |
| Every 4 steps | 98.413% | 99.121% | 99.463% | 99.365% | 98.389% |
| Every 16 steps | 98.340% | 99.121% | 99.292% | 99.585% | 97.949% |
| Top 0.5% | 98.267% | 98.999% | 99.219% | 99.390% | 98.218% |
| Top 2% | 98.389% | 99.243% | 99.561% | 99.463% | 98.486% |

Checking every eight actions and choosing the top 2% gained 27 clean successes, including 19 on RJ45. The change comprised 22 fewer pure timeouts and five fewer safety failures. Its paired 95% interval covers zero. The four-action schedule collected the most failures during training, yet the two-percent schedule had the highest development success. All four methods had lower effective sample sizes for weighted failures per launch than ordinary PPO.

| Training run | Completions | Failures | Safety | Timeout | Root ESS | Mean arm SD | Model SHA prefix |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary PPO | 4,562,800 | 51,241 | 39,402 | 11,839 | 51,241 | 0.2987 | 2695df90 |
| Every 4 steps | 3,961,862 | 68,370 | 51,891 | 16,479 | 46,458 | 0.3045 | 037bc3d6 |
| Every 16 steps | 4,339,086 | 58,866 | 45,314 | 13,552 | 48,761 | 0.2998 | ddb65853 |
| Top 0.5% | 4,375,767 | 59,776 | 46,656 | 13,120 | 50,202 | 0.3002 | fe16c4f1 |
| Top 2% | 4,053,979 | 66,352 | 50,934 | 15,418 | 45,261 | 0.3000 | 65435544 |

<details>

<summary>How outcomes changed on paired trials</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Every 4 steps | 22 | 15 | 99 | 99 | 45 | 41 | 1 | 4 | 11 | 0.23 |
| Every 16 steps | 18 | 27 | 101 | 101 | 49 | 48 | 3 | 4 | -8 | 0.09 |
| Top 0.5% | 25 | 28 | 103 | 115 | 50 | 51 | 1 | 2 | -16 | 0.10 |
| Top 2% | 23 | 24 | 110 | 104 | 52 | 30 | 1 | 1 | 27 | 0.53 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](tuneStudyOutcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

[Pilot checks](tunePilot.json) · [Matched development results](tuneStudy.json) · [Audit code](tune_study.py)

## Independent replication of the split schedule (Top 2%)

Did not meet both predeclared criteria. Both pairs improved, by 48 and 37 trials. The pooled difference was +0.052 percentage points, with a paired 95% interval from −0.015 to +0.121. This interval includes zero.

The [locked plan](choiceWave5.json) used new training seeds and four new evaluation tables. The 32,768 training and 32,768 test slots were mutually disjoint and had no exact task-state matches in the 80 reference tables. The [replication report](confirmTune53.json) records each table, both paired launches, the model hashes and all 20 evaluation logs by digest.

![New pairs and pooled change](confirmTune53.png)

[中文图](confirmTune53CN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 80,857 | 98.702% | 870 | 193 | 67,788 | 80,824 |
| 86/87 Ordinary, entropy zero | 81,056 | 98.945% | 650 | 214 | 71,835 | 81,034 |
| 86/87 Top 2% | 81,104 | 99.004% | 599 | 217 | 71,716 | 81,077 |
| 88/89 Ordinary, entropy zero | 80,986 | 98.860% | 715 | 219 | 71,699 | 80,954 |
| 88/89 Top 2% | 81,023 | 98.905% | 674 | 223 | 71,597 | 80,997 |

Each row covers 81,920 trials. The early columns count clean completions by actions 100 and 350. The decision uses all 375 actions.

| Contrast | Change in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | +0.059 [-0.032, +0.151] | +0.201 | -0.079 | +0.024 | -0.018 | +0.165 |
| Pair 2 | +0.045 [-0.053, +0.145] | -0.012 | +0.018 | +0.171 | +0.012 | +0.037 |
| Equal average | +0.052 [-0.015, +0.121] | +0.095 | -0.031 | +0.098 | -0.003 | +0.101 |
| Method vs 53,000 | +0.252 [+0.165, +0.340] | -0.089 | +0.052 | -0.012 | +0.006 | +1.303 |
| Ordinary vs 53,000 | +0.200 [+0.110, +0.290] | -0.183 | +0.082 | -0.110 | +0.009 | +1.202 |

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Pair 1 | +0.165 [-0.125, +0.456] | +0.032 [-0.060, +0.125] |
| Pair 2 | +0.037 [-0.251, +0.318] | +0.047 [-0.054, +0.148] |
| Equal average | +0.101 [-0.095, +0.297] | +0.040 [-0.029, +0.109] |
| Method vs 53,000 | +1.303 [+1.025, +1.594] | -0.011 [-0.094, +0.074] |
| Ordinary vs 53,000 | +1.202 [+0.907, +1.497] | -0.050 [-0.136, +0.034] |

| Table | Pair 1 won | Lost | Net | Pair 2 won | Lost | Net | Mean pp omitting table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2455000 | 159 | 141 | 18 | 173 | 167 | 6 | +0.050 |
| 2455100 | 176 | 158 | 18 | 208 | 185 | 23 | +0.036 |
| 2455200 | 167 | 152 | 15 | 159 | 179 | -20 | +0.073 |
| 2455300 | 165 | 168 | -3 | 186 | 158 | 28 | +0.049 |

Changes in percentage points use the paired evaluations with equal weight for both pairs. Omitting a table is a sensitivity check only. The intervals describe variation in evaluation slots for these specific trained policies.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 86/87 Ordinary, entropy zero | 52,107 | 41,820 | 10,287 | 52,107 | 52,107 | 0.3002 | 13.517% |
| 86/87 Top 2% | 65,965 | 51,118 | 14,847 | 55,187 | 45,395 | 0.3047 | 12.404% |
| 88/89 Ordinary, entropy zero | 50,248 | 39,146 | 11,102 | 50,248 | 50,248 | 0.3023 | 13.432% |
| 88/89 Top 2% | 68,560 | 52,315 | 16,245 | 56,516 | 46,582 | 0.3043 | 12.407% |

### How much did the two training runs differ?

Each column of success counts uses the same 81,920 trials. The two runs per arm differ in both training random streams and initial-state catalogs. The separately selected run on workers 66/67 uses a different evaluation bank and is excluded here.

| Arm | 86/87 clean | 88/89 clean | Only second | Only first | Both fail | Second minus first, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 81,056 | 80,986 | 660 | 730 | 204 | −0.085 [−0.184, +0.013] |
| Method | 81,104 | 81,023 | 623 | 704 | 193 | −0.099 [−0.199, −0.003] |

The change in the method advantage between these two runs is −0.013 [−0.154, +0.122] percentage points. We computed both paired differences on each trial before drawing slots jointly. These intervals capture uncertainty in evaluation slots, conditional on the trained policies. Two training runs do not establish a general range for variation between seeds.

[Run comparison](confirmTune53Pairs.json) from [training_pairs.py](training_pairs.py). Reproduce after scoring all trials.

    ./pyfast "$a/training_pairs.py" "$root" "$a/confirmTune53.json" > confirmTune53Pairs.json


<details>

<summary>Changes in individual outcomes</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair 1 | 85 | 72 | 418 | 375 | 164 | 172 | 1 | 6 | 48 | 0.19 |
| Pair 2 | 105 | 83 | 446 | 422 | 175 | 184 | 0 | 5 | 37 | −0.02 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](confirmTune53Outcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

Across both trained pairs the method had 92 fewer safety failures and seven more pure timeouts. The improvement appeared on RJ45 and on the other four tasks combined. The two training pairs are insufficient to establish a general advantage. No extension of these evaluation tables enters the decision.

The [start-type breakdown](TYPES.md) locates 101 additional successes in near-assembled starts and 16 fewer across the other six types. This exploratory comparison leaves the overall decision unchanged.

## Screening the reset mixture and half-life

The original reset proposal mixes 50% uniform starts with 50% draws based on observed failures per action. Estimates decay with a half-life of 300 policy updates. We varied the adaptive fraction or the half-life, one at a time. The 75% setting allows a maximum initial importance weight of 4. All other bounds follow directly from the uniform fraction. Observed cohorts are closed before their outcomes are used. We checked both update boundaries on 128-update pilots on the original host before training on the parallel host.

We [locked Half-life 900](choiceWave6.json) for two independent training pairs. It gained 33 successes on the development table.

![Success and paired change on the development table](memoryStudy.png)

[中文图](memoryStudyCN.png)

| Policy | Successes | Five-task mean | Safety | Timeout | Won | Lost | Δ pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start at 53k | 20,206 | 98.662% | 214 | 60 | — | — | — |
| Ordinary PPO | 20,254 | 98.896% | 162 | 64 | — | — | — |
| 25% adaptive | 20,278 | 99.014% | 143 | 59 | 179 | 155 | +0.117 [−0.055, +0.292] |
| 75% adaptive | 20,258 | 98.916% | 172 | 50 | 176 | 172 | +0.020 [−0.166, +0.205] |
| Half-life 100 | 20,260 | 98.926% | 150 | 70 | 174 | 168 | +0.029 [−0.159, +0.217] |
| Half-life 900 | 20,287 | 99.058% | 148 | 45 | 184 | 151 | +0.161 [−0.014, +0.340] |

| Policy | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|
| Start at 53k | 98.560% | 99.219% | 99.219% | 99.438% | 96.875% |
| Ordinary PPO | 98.315% | 99.219% | 99.365% | 99.561% | 98.022% |
| 25% adaptive | 98.462% | 99.146% | 99.585% | 99.585% | 98.291% |
| 75% adaptive | 98.584% | 99.097% | 99.487% | 99.536% | 97.876% |
| Half-life 100 | 98.193% | 99.243% | 99.390% | 99.609% | 98.193% |
| Half-life 900 | 98.633% | 99.243% | 99.487% | 99.609% | 98.315% |

With a 900-update half-life, all five tasks gained successes on this table. Large gear gained 13 and RJ45 gained 12 of the 33 additional successes. There were 14 fewer safety failures and 19 fewer pure timeouts. The interval for the overall gain includes zero. The 75% adaptive setting collected the most training failures but produced only four additional successes in evaluation.

| Training run | Completions | Failures | Safety | Timeout | Root ESS | Mean arm SD | Model SHA prefix |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary PPO | 4,562,800 | 51,241 | 39,402 | 11,839 | 51,241 | 0.2987 | 2695df90 |
| 25% adaptive | 4,598,552 | 64,619 | 51,724 | 12,895 | 55,098 | 0.2965 | 27293486 |
| 75% adaptive | 4,760,836 | 102,772 | 87,685 | 15,087 | 58,803 | 0.2986 | c5b89bdc |
| Half-life 100 | 4,621,855 | 80,092 | 65,081 | 15,011 | 57,409 | 0.3002 | 3c27127d |
| Half-life 900 | 4,658,634 | 85,540 | 70,736 | 14,804 | 57,377 | 0.3013 | d3bcf7bd |

<details>

<summary>How outcomes changed on paired trials</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% adaptive | 26 | 19 | 105 | 93 | 48 | 43 | 2 | 2 | 24 | 0.62 |
| 75% adaptive | 24 | 19 | 98 | 111 | 54 | 42 | 1 | 3 | 4 | −0.27 |
| Half-life 100 | 21 | 24 | 103 | 88 | 50 | 56 | 1 | 1 | 6 | 0.73 |
| Half-life 900 | 27 | 22 | 106 | 92 | 51 | 37 | 0 | 5 | 33 | −0.33 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](memoryStudyOutcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

[Pilot checks](memoryPilot.json) · [Matched development results](memoryStudy.json) · [Audit code](memory_study.py)

### Direct comparison with the original history sampler

The same host ran the reference with a 50% history mixture and a half-life of 300 updates. It already gained 24 successes over ordinary PPO in this screen. Each row below changes one setting and compares 20,480 paired trials with this reference. These secondary comparisons were computed after the choice was locked.

| Change | Won | Lost | Net | Difference in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% adaptive | 164 | 164 | 0 | 0.000 [-0.184, +0.183] | -11 | -2 | +18 | +4 | -9 |
| 75% adaptive | 152 | 172 | -20 | -0.098 [-0.276, +0.083] | -6 | -4 | +14 | +2 | -26 |
| Half-life 100 | 153 | 171 | -18 | -0.088 [-0.272, +0.092] | -22 | +2 | +10 | +5 | -13 |
| Half-life 900 | 159 | 150 | +9 | +0.044 [-0.135, +0.219] | -4 | +2 | +14 | +5 | -8 |

The 900-update version gained nine successes, with 14 more on the 12 mm peg and eight fewer on RJ45. It recorded three more safety failures and 12 fewer pure timeouts in total. All four intervals include zero. They account for repeated initial states within this table and exclude variation across training runs.

[Paired outcomes and failure counts](proposalReference.json) · [Reproduction code](proposal_comparison.py)

## Independent replication of the reset schedule (Half-life 900)

Met both predeclared criteria. The two newly trained pairs gained 50 and 155 clean completions. Pooling both gives 205 additional successes across 163,840 trials, a gain of 0.125 percentage points with a paired 95% interval of +0.058 to +0.192.

The [locked plan](choiceWave6.json) used new training seeds and four new evaluation tables. The 32,768 training and 32,768 test slots were mutually disjoint and had no exact task-state matches in the 88 reference tables. The [replication report](confirmMemory53.json) records each table, both paired launches, the model hashes and all 20 evaluation logs by digest.

![New pairs and pooled change](confirmMemory53.png)

[中文图](confirmMemory53CN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 80,813 | 98.649% | 902 | 205 | 67,846 | 80,780 |
| 90/91 Ordinary, entropy zero | 81,035 | 98.920% | 664 | 221 | 72,257 | 81,009 |
| 90/91 Half-life 900 | 81,085 | 98.981% | 615 | 220 | 71,885 | 81,067 |
| 92/93 Ordinary, entropy zero | 81,015 | 98.895% | 661 | 244 | 71,931 | 80,998 |
| 92/93 Half-life 900 | 81,170 | 99.084% | 562 | 188 | 72,012 | 81,149 |

Each row covers 81,920 trials. The early columns count clean completions by actions 100 and 350. The decision uses all 375 actions.

| Contrast | Change in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | +0.061 [-0.036, +0.153] | +0.214 | +0.116 | +0.122 | -0.110 | -0.037 |
| Pair 2 | +0.189 [+0.099, +0.284] | +0.110 | +0.238 | +0.195 | +0.110 | +0.293 |
| Equal average | +0.125 [+0.058, +0.192] | +0.162 | +0.177 | +0.159 | 0.000 | +0.128 |
| Method vs 53,000 | +0.384 [+0.293, +0.475] | -0.031 | +0.290 | +0.162 | +0.156 | +1.343 |
| Ordinary vs 53,000 | +0.259 [+0.168, +0.349] | -0.192 | +0.113 | +0.003 | +0.156 | +1.215 |

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Pair 1 | -0.037 [-0.319, +0.242] | +0.085 [-0.010, +0.179] |
| Pair 2 | +0.293 [+0.019, +0.564] | +0.163 [+0.075, +0.255] |
| Equal average | +0.128 [-0.066, +0.326] | +0.124 [+0.058, +0.190] |
| Method vs 53,000 | +1.343 [+1.058, +1.641] | +0.144 [+0.059, +0.229] |
| Ordinary vs 53,000 | +1.215 [+0.931, +1.508] | +0.020 [-0.066, +0.106] |

| Table | Pair 1 won | Lost | Net | Pair 2 won | Lost | Net | Mean pp omitting table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2456000 | 145 | 148 | -3 | 166 | 126 | 40 | +0.137 |
| 2456100 | 179 | 151 | 28 | 161 | 126 | 35 | +0.116 |
| 2456200 | 156 | 150 | 6 | 180 | 142 | 38 | +0.131 |
| 2456300 | 186 | 167 | 19 | 172 | 130 | 42 | +0.117 |

Changes in percentage points use the paired evaluations with equal weight for both pairs. Omitting a table is a sensitivity check only. The intervals describe variation in evaluation slots for these specific trained policies.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 90/91 Ordinary, entropy zero | 48,409 | 38,453 | 9,956 | 48,409 | 48,409 | 0.2986 | 13.605% |
| 90/91 Half-life 900 | 75,429 | 62,635 | 12,794 | 75,429 | 53,228 | 0.2989 | 13.315% |
| 92/93 Ordinary, entropy zero | 48,272 | 37,898 | 10,374 | 48,272 | 48,272 | 0.3020 | 13.716% |
| 92/93 Half-life 900 | 77,731 | 64,749 | 12,982 | 77,731 | 54,752 | 0.2991 | 13.776% |

### How much did the two training runs differ?

Each column of success counts uses the same 81,920 trials. The two runs per arm differ in both training random streams and initial-state catalogs. The separately selected run on workers 66/67 uses a different evaluation bank and is excluded here.

| Arm | 90/91 clean | 92/93 clean | Only second | Only first | Both fail | Second minus first, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 81,035 | 81,015 | 677 | 697 | 208 | −0.024 [−0.124, +0.074] |
| Method | 81,085 | 81,170 | 639 | 554 | 196 | +0.104 [+0.014, +0.192] |

The change in the method advantage between these two runs is +0.128 [−0.000, +0.259] percentage points. We computed both paired differences on each trial before drawing slots jointly. These intervals capture uncertainty in evaluation slots, conditional on the trained policies. Two training runs do not establish a general range for variation between seeds.

[Run comparison](confirmMemory53Pairs.json) from [training_pairs.py](training_pairs.py). Reproduce after scoring all trials.

    ./pyfast "$a/training_pairs.py" "$root" "$a/confirmMemory53.json" > confirmMemory53Pairs.json


<details>

<summary>Changes in individual outcomes</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair 1 | 99 | 89 | 403 | 367 | 164 | 160 | 5 | 2 | 50 | 0.49 |
| Pair 2 | 77 | 58 | 412 | 329 | 190 | 137 | 3 | 6 | 155 | −0.08 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](confirmMemory53Outcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

This is the first positive replication among six methods. Across the two pairs, 148 fewer safety failures and 57 fewer pure timeouts account for the gain. Four tasks gained and the 8 mm rod was unchanged. The test covers evaluation-slot uncertainty for two trained pairs. It does not correct for configuration search or estimate training variability. The [precommitted repeat](FOLLOWUP.md) will test this exact recipe again using two new training pairs and four new tables. Its result will be reported separately.

## One additional test of the first confirmed gain (Half-life 900)

Did not meet both predeclared criteria. With no change to the 900-update half-life sampler, the two fresh pairs gained 58 and 9 successes. Across 163,840 evaluations per arm this was +0.041 percentage points, with a paired 95% interval of [−0.025, +0.108]. The first launch of both controls stopped at import because the isolated package lacked `five_terms`. Neither simulator started and neither run made an update. We retained both logs, restored the six files from the locked revision, verified the 65-file manifest and started both controls with the registered seeds.

The [locked plan](choiceWave30.json) used new training seeds and four new evaluation tables. The 32,768 training and 32,768 test slots were mutually disjoint and had no exact task-state matches in the 96 reference tables. The [replication report](confirmRepeat53.json) records each table, both paired launches, the model hashes and all 20 evaluation logs by digest.

![New pairs and pooled change](confirmRepeat53.png)

[中文图](confirmRepeat53CN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 80,856 | 98.701% | 843 | 221 | 67,646 | 80,825 |
| 186/187 Ordinary, entropy zero | 81,086 | 98.982% | 595 | 239 | 71,480 | 81,062 |
| 186/187 Half-life 900 | 81,144 | 99.053% | 560 | 216 | 71,891 | 81,128 |
| 188/189 Ordinary, entropy zero | 81,073 | 98.966% | 614 | 233 | 71,962 | 81,054 |
| 188/189 Half-life 900 | 81,082 | 98.977% | 616 | 222 | 71,885 | 81,062 |

Each row covers 81,920 trials. The early columns count clean completions by actions 100 and 350. The decision uses all 375 actions.

| Contrast | Change in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | +0.071 [-0.020, +0.162] | +0.055 | +0.116 | +0.049 | +0.201 | -0.067 |
| Pair 2 | +0.011 [-0.081, +0.106] | +0.146 | -0.165 | -0.153 | +0.006 | +0.220 |
| Equal average | +0.041 [-0.025, +0.108] | +0.101 | -0.024 | -0.052 | +0.104 | +0.076 |
| Method vs 53,000 | +0.314 [+0.225, +0.406] | +0.058 | +0.150 | +0.018 | +0.092 | +1.251 |
| Ordinary vs 53,000 | +0.273 [+0.179, +0.366] | -0.043 | +0.174 | +0.070 | -0.012 | +1.175 |

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Pair 1 | -0.067 [-0.328, +0.188] | +0.105 [+0.013, +0.198] |
| Pair 2 | +0.220 [-0.055, +0.486] | -0.041 [-0.135, +0.057] |
| Equal average | +0.076 [-0.110, +0.262] | +0.032 [-0.033, +0.099] |
| Method vs 53,000 | +1.251 [+0.960, +1.553] | +0.079 [-0.005, +0.167] |
| Ordinary vs 53,000 | +1.175 [+0.878, +1.479] | +0.047 [-0.041, +0.136] |

| Table | Pair 1 won | Lost | Net | Pair 2 won | Lost | Net | Mean pp omitting table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2480000 | 171 | 139 | 32 | 164 | 169 | -5 | +0.033 |
| 2480100 | 140 | 151 | -11 | 180 | 176 | 4 | +0.060 |
| 2480200 | 173 | 163 | 10 | 158 | 152 | 6 | +0.042 |
| 2480300 | 168 | 141 | 27 | 172 | 168 | 4 | +0.029 |

Changes in percentage points use the paired evaluations with equal weight for both pairs. Omitting a table is a sensitivity check only. The intervals describe variation in evaluation slots for these specific trained policies.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 186/187 Ordinary, entropy zero | 49,845 | 38,777 | 11,068 | 49,845 | 49,845 | 0.3014 | 13.410% |
| 186/187 Half-life 900 | 83,873 | 69,316 | 14,557 | 83,873 | 56,853 | 0.3006 | 13.715% |
| 188/189 Ordinary, entropy zero | 51,607 | 40,882 | 10,725 | 51,607 | 51,607 | 0.3005 | 14.119% |
| 188/189 Half-life 900 | 92,370 | 77,635 | 14,735 | 92,370 | 60,524 | 0.3005 | 13.640% |

### How much did the two training runs differ?

Each column of success counts uses the same 81,920 trials. The two runs per arm differ in both training random streams and initial-state catalogs. The separately selected run on workers 66/67 uses a different evaluation bank and is excluded here.

| Arm | 186/187 clean | 188/189 clean | Only second | Only first | Both fail | Second minus first, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 81,086 | 81,073 | 678 | 691 | 156 | −0.016 [−0.115, +0.083] |
| Method | 81,144 | 81,082 | 629 | 691 | 147 | −0.076 [−0.168, +0.018] |

The change in the method advantage between these two runs is −0.060 [−0.191, +0.071] percentage points. We computed both paired differences on each trial before drawing slots jointly. These intervals capture uncertainty in evaluation slots, conditional on the trained policies. Two training runs do not establish a general range for variation between seeds.

[Run comparison](confirmRepeat53Pairs.json) from [training_pairs.py](training_pairs.py). Reproduce after scoring all trials.

    ./pyfast "$a/training_pairs.py" "$root" "$a/confirmRepeat53.json" > confirmRepeat53Pairs.json


<details>

<summary>Changes in individual outcomes</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair 1 | 87 | 78 | 388 | 361 | 177 | 155 | 5 | 6 | 58 | −0.36 |
| Pair 2 | 97 | 84 | 397 | 409 | 180 | 172 | 5 | 8 | 9 | 0.34 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](confirmRepeat53Outcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

The [initial test and the fixed repeat](LONG_MEMORY.md) are reported separately. The repeat failed to establish an improvement under [the registered rule](FOLLOWUP.md). There is no combined test across the selected and follow-up pairs. The [breakdown by prior outcomes](DIFFICULTY.md) uses only the starting policy to define groups.

## Combining delayed resets with safety splits

These four settings combine adaptive initial states with per-action safety splitting. The first percentage in each row is the probability of using the adaptive reset distribution within each task. The second limits copies as a fraction of same-task lanes available at that action. Each request and its priority use risk divided by the product D of fan counts along the path. The raw loss weight on each leaf is its original reset ratio p/q multiplied by the same-task thinning correction n/(n−m) and divided by D. The history estimate receives 1/D per leaf, so each retained start contributes one observation across descendants. The first two changes to the reset distribution were tested in 128-update pilots. Selection compares the five-task success rate only with ordinary PPO. Comparisons against individual components are exploratory.

We [locked 50% resets, 25% capacity](choiceWave7.json) for two independent training pairs. It gained 30 successes on the development table.

![Success and paired change on the development table](blendStudy.png)

[中文图](blendStudyCN.png)

| Policy | Successes | Five-task mean | Safety | Timeout | Won | Lost | Δ pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start at 53k | 20,206 | 98.662% | 214 | 60 | — | — | — |
| Ordinary PPO | 20,254 | 98.896% | 162 | 64 | — | — | — |
| 25% resets, 25% capacity | 20,272 | 98.984% | 147 | 61 | 177 | 159 | +0.088 [−0.107, +0.275] |
| 50% resets, 25% capacity | 20,284 | 99.043% | 150 | 46 | 177 | 147 | +0.146 [−0.039, +0.335] |
| 25% resets, 50% capacity | 20,264 | 98.945% | 162 | 54 | 183 | 173 | +0.049 [−0.139, +0.239] |
| 50% resets, 50% capacity | 20,265 | 98.950% | 165 | 50 | 171 | 160 | +0.054 [−0.134, +0.244] |

| Policy | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|
| Start at 53k | 98.560% | 99.219% | 99.219% | 99.438% | 96.875% |
| Ordinary PPO | 98.315% | 99.219% | 99.365% | 99.561% | 98.022% |
| 25% resets, 25% capacity | 98.706% | 99.243% | 99.512% | 99.536% | 97.925% |
| 50% resets, 25% capacity | 98.633% | 99.341% | 99.390% | 99.438% | 98.413% |
| 25% resets, 50% capacity | 98.682% | 99.072% | 99.316% | 99.561% | 98.096% |
| 50% resets, 50% capacity | 98.413% | 99.121% | 99.585% | 99.414% | 98.218% |

All four configurations improved on the development control by 18, 30, 10 and 11 successes. With half of each task's reset probability assigned to its history sampler and a quarter of the reset capacity available to copies, the nominated combination gained 30 successes versus ordinary PPO. This was four more than the matched split-only variant and six more than the history-only run. The [nine-policy paired comparison](BLEND_CN.md) shows why this one table does not establish a positive interaction.

| Training run | Completions | Failures | Safety | Timeout | Root ESS | Mean arm SD | Model SHA prefix |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary PPO | 4,562,800 | 51,241 | 39,402 | 11,839 | 51,241 | 0.2987 | 2695df90 |
| 25% resets, 25% capacity | 4,298,656 | 105,440 | 87,056 | 18,384 | 48,852 | 0.3021 | 03f44e09 |
| 50% resets, 25% capacity | 4,330,070 | 132,340 | 111,434 | 20,906 | 50,889 | 0.3018 | d2f016e5 |
| 25% resets, 50% capacity | 4,229,751 | 125,286 | 104,918 | 20,368 | 46,580 | 0.3055 | 472d38c9 |
| 50% resets, 50% capacity | 4,222,817 | 150,657 | 128,323 | 22,334 | 45,926 | 0.3089 | fbd5ce73 |

### Separate comparisons with the two components

Each row compares the same 20,480 trials to two earlier runs on this host. The split-only policy uses 25% capacity and risk divided by D. The reset-only policy draws from failure history half of the time. These comparisons did not influence the choice of candidate. Net entries count additional clean successes. Intervals condition on the trained policies.

| Reset mix, copy capacity | Net vs split | pp [95% interval] | Net vs reset | pp [95% interval] |
|---|---:|---:|---:|---:|
| 25% resets, 25% capacity | -8 | -0.039 [-0.230, 0.144] | -6 | -0.029 [-0.211, 0.150] |
| 50% resets, 25% capacity | +4 | +0.020 [-0.168, 0.204] | +6 | +0.029 [-0.146, 0.206] |
| 25% resets, 50% capacity | -16 | -0.078 [-0.269, 0.106] | -14 | -0.068 [-0.255, 0.107] |
| 50% resets, 50% capacity | -15 | -0.073 [-0.264, 0.111] | -13 | -0.063 [-0.243, 0.129] |

<details>

<summary>How outcomes changed on paired trials</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25% resets, 25% capacity | 25 | 25 | 101 | 86 | 51 | 48 | 3 | 3 | 18 | 0.30 |
| 50% resets, 25% capacity | 26 | 22 | 98 | 90 | 53 | 35 | 3 | 3 | 30 | 0.25 |
| 25% resets, 50% capacity | 28 | 19 | 101 | 110 | 54 | 44 | 1 | 1 | 10 | 0.16 |
| 50% resets, 50% capacity | 20 | 21 | 102 | 100 | 49 | 39 | 1 | 5 | 11 | 0.41 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](blendStudyOutcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

[Pilot checks](blendPilot.json) · [Matched development results](blendStudy.json) · [Audit code](blend_study.py)

## Independent replication of the selected combined sampler (50% resets, 25% capacity)

Did not meet both predeclared criteria. The two training pairs changed by −58 and +66 clean successes. Across 163,840 trials per arm, the combined sampler gained eight successes. There were 46 fewer safety failures and 38 more timeouts. The average change of +0.005 percentage points has a paired 95% interval of [−0.061, +0.072].

The [locked plan](choiceWave7.json) used new training seeds and four new evaluation tables. The 32,768 training and 32,768 test slots were mutually disjoint and had no exact task-state matches in the 104 reference tables. The [replication report](confirmBlend53.json) records each table, both paired launches, the model hashes and all 20 evaluation logs by digest.

![New pairs and pooled change](confirmBlend53.png)

[中文图](confirmBlend53CN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 80,891 | 98.744% | 819 | 210 | 67,816 | 80,861 |
| 94/95 Ordinary, entropy zero | 81,133 | 99.039% | 558 | 229 | 71,925 | 81,110 |
| 94/95 50% resets, 25% capacity | 81,075 | 98.969% | 591 | 254 | 71,280 | 81,055 |
| 96/97 Ordinary, entropy zero | 81,044 | 98.931% | 669 | 207 | 71,767 | 81,028 |
| 96/97 50% resets, 25% capacity | 81,110 | 99.011% | 590 | 220 | 71,823 | 81,088 |

Each row covers 81,920 trials. The early columns count clean completions by actions 100 and 350. The decision uses all 375 actions.

| Contrast | Change in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | -0.071 [-0.164, +0.027] | -0.043 | -0.055 | -0.092 | -0.067 | -0.098 |
| Pair 2 | +0.081 [-0.012, +0.171] | +0.348 | -0.006 | +0.012 | +0.067 | -0.018 |
| Equal average | +0.005 [-0.061, +0.072] | +0.153 | -0.031 | -0.040 | 0.000 | -0.058 |
| Method vs 53,000 | +0.246 [+0.158, +0.338] | -0.064 | -0.204 | +0.119 | +0.122 | +1.257 |
| Ordinary vs 53,000 | +0.241 [+0.156, +0.330] | -0.217 | -0.174 | +0.159 | +0.122 | +1.315 |

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Pair 1 | -0.098 [-0.364, +0.171] | -0.064 [-0.161, +0.035] |
| Pair 2 | -0.018 [-0.297, +0.260] | +0.105 [+0.010, +0.199] |
| Equal average | -0.058 [-0.250, +0.130] | +0.021 [-0.047, +0.090] |
| Method vs 53,000 | +1.257 [+0.960, +1.548] | -0.007 [-0.089, +0.081] |
| Ordinary vs 53,000 | +1.315 [+1.018, +1.614] | -0.027 [-0.108, +0.058] |

| Table | Pair 1 won | Lost | Net | Pair 2 won | Lost | Net | Mean pp omitting table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2457000 | 148 | 183 | -35 | 177 | 177 | 0 | +0.035 |
| 2457100 | 148 | 172 | -24 | 178 | 121 | 57 | -0.020 |
| 2457200 | 162 | 169 | -7 | 148 | 163 | -15 | +0.024 |
| 2457300 | 161 | 153 | 8 | 188 | 164 | 24 | -0.020 |

Changes in percentage points use the paired evaluations with equal weight for both pairs. Omitting a table is a sensitivity check only. The intervals describe variation in evaluation slots for these specific trained policies.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 94/95 Ordinary, entropy zero | 49,788 | 39,168 | 10,620 | 49,788 | 49,788 | 0.3005 | 14.078% |
| 94/95 50% resets, 25% capacity | 135,564 | 114,451 | 21,113 | 77,983 | 50,246 | 0.3033 | 12.750% |
| 96/97 Ordinary, entropy zero | 47,775 | 37,175 | 10,600 | 47,775 | 47,775 | 0.3017 | 14.144% |
| 96/97 50% resets, 25% capacity | 99,418 | 78,884 | 20,534 | 74,747 | 49,188 | 0.3036 | 12.788% |

### How much did the two training runs differ?

Each column of success counts uses the same 81,920 trials. The two runs per arm differ in both training random streams and initial-state catalogs. The separately selected run on workers 66/67 uses a different evaluation bank and is excluded here.

| Arm | 94/95 clean | 96/97 clean | Only second | Only first | Both fail | Second minus first, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 81,133 | 81,044 | 612 | 701 | 175 | −0.109 [−0.205, −0.013] |
| Method | 81,075 | 81,110 | 677 | 642 | 168 | +0.043 [−0.051, +0.138] |

The change in the method advantage between these two runs is +0.151 [+0.019, +0.283] percentage points. We computed both paired differences on each trial before drawing slots jointly. These intervals capture uncertainty in evaluation slots, conditional on the trained policies. Two training runs do not establish a general range for variation between seeds.

[Run comparison](confirmBlend53Pairs.json) from [training_pairs.py](training_pairs.py). Reproduce after scoring all trials.

    ./pyfast "$a/training_pairs.py" "$root" "$a/confirmBlend53.json" > confirmBlend53Pairs.json


<details>

<summary>Changes in individual outcomes</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair 1 | 117 | 104 | 325 | 376 | 177 | 197 | 6 | 1 | -58 | 0.76 |
| Pair 2 | 133 | 70 | 399 | 377 | 159 | 178 | 3 | 9 | 66 | 0.25 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](confirmBlend53Outcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

A [post-hoc breakdown of training slots](blendSlots53.json) shows why raw failure counts can be misleading. Among 16,384 slots per pair, the top 164 ranked by the combined sampler's safety counts accounted for 92.05% and 85.02% of the excess safety terminations. In the first pair, the leading three slots produced 36,796 safety terminations versus 829 in ordinary PPO while occupying 0.101% of the sampler's steps. The corresponding per-epoch loss coefficients summed to 831.5 versus 829. These are sums of coefficients, not gradient measurements. The [calculation](blend_slots.py) also reverses which arm ranks the slots. It breaks ties by worker then slot and reports both extremes across tied choices. [Results by task and initial-state family](confirmBlend53Cells.json) use the four evaluation tables and do not affect the decision.

## Screening different ways to estimate risk and cost

These four proposals ran on the original host against its [matched ordinary model](historyScreen.json), which succeeded in 20,240 of 20,480 trials. Their adaptive fraction is 50% and the decay half-life is 300 updates. Each proposal uses smoothed estimates of failure probability f and duration L. The variants with a start type pool 32 pseudo-observations from the task into the observed start type, then add 32 from that type to the individual slot. This pooling describes the episodes actually drawn. Only the five tasks receive equal quotas. In the variance variants the score is √(f(1−f)/L), which gives less priority to near-certain failures. The other scores are √(f/L) and √f divided by the fourth root of L. We chose these as empirical alternatives. The [reference replay](priorReplay66.json) verifies the 40 original probability updates before substituting the alternatives on the same past observations. It does not model subsequent changes to those observations or the policy.

We [locked Start type and variance](choiceWave8.json) for two independent training pairs. It gained 58 successes on the development table.

![Success and paired change on the development table](priorStudy.png)

[中文图](priorStudyCN.png)

| Policy | Successes | Five-task mean | Safety | Timeout | Won | Lost | Δ pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start at 53k | 20,209 | 98.677% | 206 | 65 | — | — | — |
| Ordinary PPO | 20,240 | 98.828% | 182 | 58 | — | — | — |
| Start type and variance | 20,298 | 99.111% | 135 | 47 | 198 | 140 | +0.283 [+0.110, +0.469] |
| Start type | 20,258 | 98.916% | 167 | 55 | 205 | 187 | +0.088 [−0.116, +0.294] |
| Variance | 20,260 | 98.926% | 174 | 46 | 191 | 171 | +0.098 [−0.093, +0.287] |
| Start type, fourth root cost | 20,259 | 98.921% | 156 | 65 | 190 | 171 | +0.093 [−0.094, +0.283] |

| Policy | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|
| Start at 53k | 98.779% | 99.048% | 99.390% | 99.390% | 96.777% |
| Ordinary PPO | 97.925% | 99.170% | 99.512% | 99.561% | 97.974% |
| Start type and variance | 98.657% | 99.121% | 99.487% | 99.658% | 98.633% |
| Start type | 98.389% | 98.999% | 99.512% | 99.512% | 98.169% |
| Variance | 98.169% | 99.170% | 99.512% | 99.316% | 98.462% |
| Start type, fourth root cost | 98.535% | 99.170% | 99.414% | 99.609% | 97.876% |

Pooling by start type together with the variance score was the leading development configuration. It gained 30 clean completions on the large gear and 27 on RJ45. The three other settings ranged from +18 to +20 overall. The [four-way contrast](PRIOR.md) includes a history-only reference. It cannot establish an interaction from a single training pair. The four endpoints and their development data remain separate from confirmation.

| Training run | Completions | Failures | Safety | Timeout | Root ESS | Mean arm SD | Model SHA prefix |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary PPO | 4,557,733 | 49,575 | 38,426 | 11,149 | 49,575 | 0.3050 | 89e70245 |
| Start type and variance | 4,365,312 | 64,298 | 50,861 | 13,437 | 54,693 | 0.3039 | 82b90d7c |
| Start type | 4,334,914 | 81,442 | 65,557 | 15,885 | 55,651 | 0.3041 | 0114d461 |
| Variance | 4,582,016 | 66,635 | 51,638 | 14,997 | 57,615 | 0.3044 | 73c67c1b |
| Start type, fourth root cost | 4,132,020 | 76,385 | 59,004 | 17,381 | 58,871 | 0.3053 | bf670ab3 |

<details>

<summary>How outcomes changed on paired trials</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Start type and variance | 27 | 22 | 118 | 78 | 53 | 40 | 4 | 2 | 58 | −0.05 |
| Start type | 31 | 27 | 123 | 111 | 51 | 49 | 2 | 3 | 18 | 0.07 |
| Variance | 20 | 19 | 118 | 111 | 53 | 41 | 1 | 1 | 20 | 1.08 |
| Start type, fourth root cost | 25 | 18 | 120 | 105 | 45 | 48 | 5 | 1 | 19 | 0.50 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](priorStudyOutcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

[Pilot checks](priorPilot.json) · [Matched development results](priorStudy.json) · [Audit code](prior_study.py)

## Independent replication of the initial-state risk estimate (Start type and variance)

Did not meet both predeclared criteria. Both training pairs gained a few clean completions. The paired interval for the pooled difference includes zero.

The [locked plan](choiceWave8.json) used new training seeds and four new evaluation tables. The 32,768 training and 32,768 test slots were mutually disjoint and had no exact task-state matches in the 112 reference tables. The [replication report](confirmPrior53.json) records each table, both paired launches, the model hashes and all 20 evaluation logs by digest.

![New pairs and pooled change](confirmPrior53.png)

[中文图](confirmPrior53CN.png)

| Policy | Successes | Rate | Safety | Timeout | By 4 s | By 14 s |
|---|---:|---:|---:|---:|---:|---:|
| 53,000 | 80,820 | 98.657% | 881 | 219 | 67,411 | 80,789 |
| 98/99 Ordinary, entropy zero | 81,041 | 98.927% | 649 | 230 | 71,589 | 81,025 |
| 98/99 Start type and variance | 81,047 | 98.934% | 617 | 256 | 71,831 | 81,029 |
| 100/101 Ordinary, entropy zero | 81,145 | 99.054% | 567 | 208 | 71,634 | 81,119 |
| 100/101 Start type and variance | 81,149 | 99.059% | 543 | 228 | 71,715 | 81,131 |

Each row covers 81,920 trials. The early columns count clean completions by actions 100 and 350. The decision uses all 375 actions.

| Contrast | Change in pp [95% interval] | Large gear | Peg 16 | Peg 12 | Rod 8 | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | +0.007 [-0.083, +0.097] | +0.098 | +0.018 | -0.031 | +0.073 | -0.122 |
| Pair 2 | +0.005 [-0.088, +0.098] | +0.232 | +0.177 | -0.024 | -0.079 | -0.281 |
| Equal average | +0.006 [-0.060, +0.072] | +0.165 | +0.098 | -0.027 | -0.003 | -0.201 |
| Method vs 53,000 | +0.339 [+0.252, +0.430] | +0.162 | +0.204 | -0.027 | +0.247 | +1.111 |
| Ordinary vs 53,000 | +0.333 [+0.246, +0.422] | -0.003 | +0.107 | 0.000 | +0.250 | +1.312 |

| Contrast | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|
| Pair 1 | -0.122 [-0.372, +0.132] | +0.040 [-0.055, +0.134] |
| Pair 2 | -0.281 [-0.556, +0.005] | +0.076 [-0.015, +0.169] |
| Equal average | -0.201 [-0.394, -0.006] | +0.058 [-0.008, +0.124] |
| Method vs 53,000 | +1.111 [+0.818, +1.416] | +0.146 [+0.065, +0.229] |
| Ordinary vs 53,000 | +1.312 [+1.027, +1.596] | +0.089 [+0.003, +0.175] |

| Table | Pair 1 won | Lost | Net | Pair 2 won | Lost | Net | Mean pp omitting table |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2458000 | 152 | 152 | 0 | 152 | 141 | 11 | -0.001 |
| 2458100 | 159 | 156 | 3 | 174 | 164 | 10 | -0.002 |
| 2458200 | 183 | 173 | 10 | 143 | 150 | -7 | +0.006 |
| 2458300 | 167 | 174 | -7 | 143 | 153 | -10 | +0.022 |

Changes in percentage points use the paired evaluations with equal weight for both pairs. Omitting a table is a sensitivity check only. The intervals describe variation in evaluation slots for these specific trained policies.

| Run | Failures | Safety | Timeout | Failure roots | Root ESS | Arm SD | Above 0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 98/99 Ordinary, entropy zero | 51,535 | 41,139 | 10,396 | 51,535 | 51,535 | 0.3004 | 14.068% |
| 98/99 Start type and variance | 64,503 | 51,982 | 12,521 | 64,503 | 55,038 | 0.2968 | 14.094% |
| 100/101 Ordinary, entropy zero | 51,059 | 41,216 | 9,843 | 51,059 | 51,059 | 0.3006 | 13.743% |
| 100/101 Start type and variance | 69,498 | 56,767 | 12,731 | 69,498 | 58,784 | 0.2976 | 14.052% |

### How much did the two training runs differ?

Each column of success counts uses the same 81,920 trials. The two runs per arm differ in both training random streams and initial-state catalogs. The separately selected run on workers 66/67 uses a different evaluation bank and is excluded here.

| Arm | 98/99 clean | 100/101 clean | Only second | Only first | Both fail | Second minus first, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 81,041 | 81,145 | 709 | 605 | 170 | +0.127 [+0.030, +0.224] |
| Method | 81,047 | 81,149 | 693 | 591 | 180 | +0.125 [+0.032, +0.215] |

The change in the method advantage between these two runs is −0.002 [−0.135, +0.127] percentage points. We computed both paired differences on each trial before drawing slots jointly. These intervals capture uncertainty in evaluation slots, conditional on the trained policies. Two training runs do not establish a general range for variation between seeds.

[Run comparison](confirmPrior53Pairs.json) from [training_pairs.py](training_pairs.py). Reproduce after scoring all trials.

    ./pyfast "$a/training_pairs.py" "$root" "$a/confirmPrior53.json" > confirmPrior53Pairs.json


<details>

<summary>Changes in individual outcomes</summary>

| Comparison | Early to clean | Clean to early | Later to clean | Clean to later | Timeout to clean | Clean to timeout | Safety to timeout | Timeout to safety | Net clean | Actions on common successes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pair 1 | 76 | 68 | 420 | 399 | 165 | 188 | 4 | 1 | 6 | −0.10 |
| Pair 2 | 73 | 59 | 379 | 373 | 160 | 176 | 7 | 3 | 4 | −0.03 |

Each transition goes from the reference to the candidate on the same trial. Early and later refer to safety failures by action five and after action five. Changes between safety failure and timeout do not affect clean success. The last column gives the mean change in actions where both succeeded. A negative value means earlier completion.

[All transitions by task and against the starting policy](confirmPrior53Outcomes.json) come from [search_outcomes.py](search_outcomes.py).

</details>

The near-grasp starts gained 33 completions overall, with 23 lost across the other six start types. See the [breakdown by start](PRIOR.md). The development lead did not carry through at its original size. Subsequent experiments use the [revised development plan](ITERATION.md).

# Testing changes to risk resampling

We vary how environments are sampled during PPO continuation. We keep the original reward, zero entropy bonus, uncapped training, and the same policy and optimizer at update 53,000. Each run uses two workers, 4,096 environments per worker and 32 actions per update. The endpoint after 1,000 updates represents 262,144,000 actions. Each candidate is compared with the [same ordinary PPO run on this host](parallelStudy.json), using matched initial catalogs, reset material and initial observations. No candidate sees alternative actions when selecting a state to copy.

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

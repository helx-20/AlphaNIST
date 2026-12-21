# Long training with limited safety splits

**After 6,000 updates, limited splitting finished 25 more trials than ordinary PPO (98.604% vs 98.481%) and 15 fewer than the starting policy (98.677%). All six paired intervals for the advantage include zero.**

![Five-task success and paired differences at each 1,000-update reading](longCurve.png)

[中文图表](longCurveCN.png)

## Matched validation

The starting checkpoint completed 20,209 of 20,480 trials cleanly (98.677%). Each reading uses the same trials and adds 262,144,000 training actions per arm. The ordinary arm uses equal reset probabilities within each task. The other arm adds only the limited safety splits described in the [original protocol](#protocol-fixed-before-training).

| Further updates | Actions per arm | Ordinary | Split | Split vs start, pp | Split vs ordinary, pp |
|---|---:|---:|---:|---:|---:|
| 1,000 | 262,144,000 | 98.584% | 98.608% | −0.068 [−0.284, +0.151] | +0.024 [−0.187, +0.244] |
| 2,000 | 524,288,000 | 98.340% | 98.501% | −0.176 [−0.407, +0.051] | +0.161 [−0.079, +0.403] |
| 3,000 | 786,432,000 | 98.560% | 98.481% | −0.195 [−0.435, +0.045] | −0.078 [−0.303, +0.158] |
| 4,000 | 1,048,576,000 | 98.306% | 98.442% | −0.234 [−0.473, +0.001] | +0.137 [−0.104, +0.377] |
| 5,000 | 1,310,720,000 | 98.359% | 98.394% | −0.283 [−0.519, −0.058] | +0.034 [−0.189, +0.262] |
| 6,000 | 1,572,864,000 | 98.481% | 98.604% | −0.073 [−0.319, +0.160] | +0.122 [−0.097, +0.338] |

The last two columns give percentage-point differences with pointwise 95% paired intervals over initial slots. All training and validation runs passed the solver checks. There is **one training trajectory per arm**. An interval can describe uncertainty on this bank without accounting for what another training run might do.

### Did the first reading miss a later recovery?

| Quantity | At 1,000 | Mean at 3,000 and 4,000 | Mean at 5,000 and 6,000 | Late vs first, pp | Late vs previous pair, pp |
|---|---:|---:|---:|---:|---:|
| Split | 98.608% | 98.462% | 98.499% | −0.110 [−0.312, +0.092] | +0.037 [−0.131, +0.205] |
| Ordinary | 98.584% | 98.433% | 98.420% | −0.164 [−0.369, +0.044] | −0.012 [−0.186, +0.155] |
| Split − ordinary | +0.024 pp | +0.029 pp | +0.078 pp | +0.054 [−0.215, +0.312] | +0.049 [−0.185, +0.282] |

The scheduling decision is **provisionally level**. The late split advantage averages +0.078 [−0.078, +0.236] percentage points. Both changes in the last two columns combine observations on each trial before resampling. The first compares with 1,000 further updates. The second is the predeclared scheduling contrast.

The final checkpoint rebounded by 43 completions from the previous reading. Averaging the last two readings leaves the split arm 0.110 percentage points below its first reading. Neither scheduling change reached the 0.2-point threshold, so this run stops at 59,000. Its positive endpoint qualifies for replication under the [selection rules](SEARCH.md) if neither shorter treatment qualifies.

### Uncertainty across checkpoints

The simultaneous 95% band below uses a common half-width of 0.332 percentage points across all 12 comparisons. It accounts for inspecting these two series together. The [history report](longHistory.json) also gives task-level late changes.

| Updates | Split vs start, pp | Split vs ordinary, pp |
|---|---:|---:|
| 1,000 | −0.068 [−0.400, +0.263] | +0.024 [−0.307, +0.356] |
| 2,000 | −0.176 [−0.508, +0.156] | +0.161 [−0.171, +0.493] |
| 3,000 | −0.195 [−0.527, +0.136] | −0.078 [−0.410, +0.254] |
| 4,000 | −0.234 [−0.566, +0.097] | +0.137 [−0.195, +0.468] |
| 5,000 | −0.283 [−0.615, +0.049] | +0.034 [−0.298, +0.366] |
| 6,000 | −0.073 [−0.405, +0.259] | +0.122 [−0.210, +0.454] |

### Which tasks changed?

The rows below show clean completions as a share of 4,096 trials in each task. Updates count from the common checkpoint at 53,000.

| Updates | Policy | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | Start | 98.78% | 99.05% | 99.39% | 99.39% | 96.78% |
| 1,000 | Ordinary | 98.05% | 99.02% | 99.58% | 99.32% | 96.95% |
| 1,000 | Split | 98.34% | 99.34% | 99.32% | 99.51% | 96.53% |
| 2,000 | Ordinary | 97.63% | 99.22% | 99.17% | 99.34% | 96.34% |
| 2,000 | Split | 98.44% | 98.93% | 99.22% | 99.39% | 96.53% |
| 3,000 | Ordinary | 98.22% | 99.29% | 99.32% | 99.27% | 96.70% |
| 3,000 | Split | 98.07% | 98.97% | 99.24% | 99.34% | 96.78% |
| 4,000 | Ordinary | 97.97% | 98.83% | 99.12% | 99.22% | 96.39% |
| 4,000 | Split | 98.05% | 98.78% | 99.24% | 99.10% | 97.05% |
| 5,000 | Ordinary | 97.80% | 98.95% | 99.34% | 98.85% | 96.85% |
| 5,000 | Split | 98.00% | 99.12% | 99.22% | 99.02% | 96.61% |
| 6,000 | Ordinary | 98.07% | 99.10% | 99.37% | 99.07% | 96.80% |
| 6,000 | Split | 98.22% | 99.05% | 99.37% | 99.02% | 97.36% |

At the last reading, gained and lost count trials where only one policy succeeded cleanly. Positive entries in the last two columns mean that the split policy had more failures of that type.

| Task | Gained | Lost | Net | Split vs ordinary, pp | Extra safety | Extra timeout |
|---|---:|---:|---:|---:|---:|---:|
| Large gear | 63 | 57 | +6 | +0.146 [−0.436, +0.718] | −4 | −2 |
| 16 mm peg | 27 | 29 | −2 | −0.049 [−0.440, +0.350] | +3 | −1 |
| 12 mm peg | 23 | 23 | 0 | 0.000 [−0.339, +0.321] | +6 | −6 |
| 8 mm rod | 25 | 27 | −2 | −0.049 [−0.395, +0.291] | −1 | +3 |
| RJ45 | 119 | 96 | +23 | +0.562 [−0.167, +1.259] | −13 | −10 |

RJ45 contributed 23 of the 25 net completions, with 13 fewer safety failures and 10 fewer timeouts. Across all tasks, 257 trials succeeded only with splitting and 232 only with ordinary training. Each task’s interval spans zero.

### Safety, timeouts and action noise

The first three counts cover 20,480 trials. Safety takes priority over any simultaneous assembly or timeout. Action counts are means among each policy’s own clean finishes. Arm SD averages the seven learned joint standard deviations. The gripper has a separate standard deviation. Clipped is the share of recorded actions exceeding the evaluation limit in at least one arm joint.

| Updates | Policy | Clean | Safety | Timeout | Mean actions | RJ45 actions | Arm SD | Gripper SD | Clipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Start | 20,209 | 206 | 65 | 62.7 | 93.9 | 0.5159 | 1.5736 | 9.39% |
| 1,000 | Ordinary | 20,190 | 244 | 46 | 60.5 | 92.1 | 0.5416 | 1.4889 | 11.93% |
| 1,000 | Split | 20,195 | 248 | 37 | 61.1 | 93.3 | 0.5535 | 1.5278 | 10.72% |
| 2,000 | Ordinary | 20,140 | 305 | 35 | 58.9 | 90.3 | 0.5427 | 1.4480 | 12.88% |
| 2,000 | Split | 20,173 | 269 | 38 | 59.5 | 90.3 | 0.5524 | 1.4425 | 11.81% |
| 3,000 | Ordinary | 20,185 | 255 | 40 | 58.2 | 88.5 | 0.5428 | 1.4037 | 12.85% |
| 3,000 | Split | 20,169 | 265 | 46 | 58.5 | 88.9 | 0.5514 | 1.3950 | 13.20% |
| 4,000 | Ordinary | 20,133 | 290 | 57 | 57.4 | 86.7 | 0.5388 | 1.3952 | 13.45% |
| 4,000 | Split | 20,161 | 278 | 41 | 58.2 | 88.1 | 0.5489 | 1.3878 | 13.68% |
| 5,000 | Ordinary | 20,144 | 294 | 42 | 56.6 | 85.7 | 0.5342 | 1.3824 | 14.38% |
| 5,000 | Split | 20,151 | 282 | 47 | 57.4 | 86.4 | 0.5454 | 1.3927 | 14.55% |
| 6,000 | Ordinary | 20,169 | 265 | 46 | 56.6 | 85.5 | 0.5332 | 1.3917 | 15.08% |
| 6,000 | Split | 20,194 | 256 | 30 | 57.0 | 86.1 | 0.5445 | 1.4031 | 14.83% |

The two arms improved early completion relative to the starting policy. At four seconds the ordinary arm led the split arm by 124 trials at the final reading. By eight seconds the split arm led by 28. Among trials both finished cleanly, splitting took 0.38 more actions on average. Both policies exceeded the execution cap more often than at the start.

### When did the successful trials finish?

The table counts clean completions by each deadline across all 20,480 held-out trials. Net counts are split minus ordinary. The final column uses only trials that succeeded under both policies. Negative changes mean fewer actions with splitting. These secondary diagnostics use the same capped actions throughout. They do not enter the decision to extend training.

| Updates | 4 s, ordinary | 4 s, split | Net by 8 s | Net by 14 s | Net by 15 s | Both succeeded | Mean change in actions |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 17,208 | 17,150 | −9 | +2 | +5 | 19,956 | +0.617 |
| 2,000 | 17,346 | 17,366 | +11 | +30 | +33 | 19,893 | +0.661 |
| 3,000 | 17,537 | 17,501 | −22 | −11 | −16 | 19,928 | +0.315 |
| 4,000 | 17,587 | 17,480 | 0 | +26 | +28 | 19,873 | +0.748 |
| 5,000 | 17,787 | 17,609 | +18 | +10 | +7 | 19,872 | +0.898 |
| 6,000 | 17,762 | 17,638 | +28 | +24 | +25 | 19,937 | +0.377 |

The [completion record](longTiming.json) includes comparisons to the starting policy, which completed 16,917 trials within four seconds and 19,927 within eight. GPU cooling pauses affect wall time only. From the second split checkpoint onward, the evaluator also checks for high temperatures every eight simulated actions and uses a cooler restart temperature.

## Training exposure

The two arms use equal numbers of simulator actions, including the continuations of copies. Completed episodes include clean finishes, safety failures and pure timeouts. Replacement of a running lane is an interruption. It never counts as an environment failure.

| Mode | Simulator steps | Completions | All failures | Safety | Timeout | Safety per 10k | Actions per completion |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 1,572,864,000 | 27,909,589 | 451,446 | 406,717 | 44,729 | 2.586 | 56.36 |
| Split | 1,572,864,000 | 25,100,749 | 530,788 | 463,534 | 67,254 | 2.947 | 62.66 |

At equal cost, splitting collected 17.58% more failures and reached 7.21% more distinct starts that produced a failure. Both a safety failure and a pure timeout occurred among the descendants of 4,958 starts. Counting each start once, the failure coefficient ESS fell 2.71%. Grouping instead by initial catalog slot gave a modest increase. The two measures answer different questions about reuse.

See the [breakdown by starting type](STARTS.md) for the sources of the extra failures and the corresponding matched validation counts.

### What reached the optimizer?

Each transition appears in each of the five PPO passes. The coefficient sum is for one pass after normalization within each rollout on each worker. Grouping by reset merges related descendants of one initial draw. Grouping by initial slot also merges different draws of the same catalog entry. Effective sample size (ESS) equals the squared sum of coefficients divided by the sum of squared group coefficients. It measures concentration and cannot estimate the number of independent gradients.

| Mode | Failures counted | Terminals | Distinct resets | Distinct slots | Coefficient sum | ESS by reset | ESS by slot |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | Safety | 406,717 | 406,717 | 13,177 | 406,717 | 406,717 | 3,331 |
| Ordinary | Timeout | 44,729 | 44,729 | 5,582 | 44,729 | 44,729 | 319 |
| Ordinary | All | 451,446 | 451,446 | 13,177 | 451,446 | 451,446 | 3,277 |
| Split | Safety | 463,534 | 435,140 | 13,145 | 416,471 | 396,574 | 3,457 |
| Split | Timeout | 67,254 | 53,807 | 5,714 | 43,883 | 44,173 | 378 |
| Split | All | 530,788 | 483,989 | 13,147 | 460,354 | 439,227 | 3,418 |

Each row covers only the preceding 1,000 updates. A family of related trajectories can finish on both sides of an interval boundary. Counts of distinct resets and ESS should be read within rows.

| Through update | Mode | Completions | Safety | Timeout | Safety resets | Safety ESS by reset | Safety ESS by slot |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | Ordinary | 4,344,191 | 66,888 | 10,130 | 66,888 | 66,888 | 2,731 |
| 1,000 | Split | 3,912,408 | 79,586 | 14,323 | 73,124 | 66,181 | 2,958 |
| 2,000 | Ordinary | 4,517,488 | 66,266 | 8,103 | 66,266 | 66,266 | 2,932 |
| 2,000 | Split | 4,030,356 | 77,128 | 12,570 | 72,058 | 65,465 | 3,209 |
| 3,000 | Ordinary | 4,627,042 | 69,629 | 7,710 | 69,629 | 69,629 | 3,121 |
| 3,000 | Split | 4,159,730 | 76,788 | 11,467 | 72,253 | 65,741 | 3,214 |
| 4,000 | Ordinary | 4,731,006 | 68,942 | 6,784 | 68,942 | 68,942 | 3,075 |
| 4,000 | Split | 4,254,198 | 76,972 | 10,346 | 72,652 | 66,392 | 3,231 |
| 5,000 | Ordinary | 4,814,837 | 67,887 | 6,236 | 67,887 | 67,887 | 3,247 |
| 5,000 | Split | 4,330,191 | 75,794 | 9,540 | 71,746 | 65,577 | 3,260 |
| 6,000 | Ordinary | 4,875,025 | 67,105 | 5,766 | 67,105 | 67,105 | 3,160 |
| 6,000 | Split | 4,413,866 | 77,266 | 9,008 | 73,316 | 67,219 | 3,173 |

### Which lanes produced failures?

Across both workers, 1,604,057 split events generated 2,009,513 extra copies. There were 202,728 four-way events and 392,667 repeat splits of half-weight sources. The learner bootstrapped 1,507,339 interrupted prefixes inside a rollout. The remaining replacements happened at rollout boundaries.

| Weight at collection | Actions | Share | Completions | Safety | Timeout | Safety per 10k | Timeout per 10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1/4 | 137,905,917 | 8.77% | 1,595,622 | 81,070 | 30,682 | 5.879 | 2.225 |
| 1/2 | 128,722,703 | 8.18% | 1,624,071 | 56,590 | 10,888 | 4.396 | 0.846 |
| 1 | 1,250,324,195 | 79.49% | 15,852,689 | 318,226 | 23,013 | 2.545 | 0.184 |
| 4/3 | 55,911,185 | 3.55% | 6,028,367 | 7,648 | 2,671 | 1.368 | 0.478 |

The 1/4 and 1/2 rows contain split continuations. The 4/3 row contains low-ranked survivors. A terminal is grouped by its weight at the final action. All earlier steps keep their weights at collection. These conditional rates describe selected states and lengths. The treatment comparison is between entire runs at equal budget.

| Task | Mode | Actions | Completions | Safety | Timeout | Safety per 10k |
|---|---:|---:|---:|---:|---:|---:|
| Large gear | Ordinary | 166,078,112 | 5,577,399 | 72,685 | 1,068 | 4.377 |
| Large gear | Split | 156,792,364 | 5,015,425 | 78,397 | 1,669 | 5.000 |
| 16 mm peg | Ordinary | 315,549,001 | 5,581,896 | 53,405 | 4,307 | 1.692 |
| 16 mm peg | Split | 309,629,489 | 5,020,881 | 58,448 | 5,585 | 1.888 |
| 12 mm peg | Ordinary | 331,099,037 | 5,584,613 | 52,454 | 4,358 | 1.584 |
| 12 mm peg | Split | 328,032,218 | 5,023,072 | 57,111 | 6,766 | 1.741 |
| 8 mm rod | Ordinary | 286,447,533 | 5,583,203 | 48,136 | 5,454 | 1.680 |
| 8 mm rod | Split | 280,062,983 | 5,021,034 | 54,499 | 5,791 | 1.946 |
| RJ45 | Ordinary | 473,690,317 | 5,582,478 | 180,037 | 29,542 | 3.801 |
| RJ45 | Split | 498,346,946 | 5,020,337 | 215,079 | 47,443 | 4.316 |

### Separate 36-update checks

| Mode | Simulator steps | Completions | Safety | Timeout | Safety resets | Safety ESS by reset |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 9,437,184 | 148,816 | 2,139 | 341 | 2,139 | 2,139 |
| Split | 9,437,184 | 133,281 | 2,707 | 529 | 2,418 | 2,164 |

The [validation record](longCurve.json) contains matched differences, task counts, execution limits and policy identifiers. The [training record](longTraining.json) contains the separate short checks, both training histories, per-weight counts, reset catalogs and coefficient summaries. The repository stores the identifiers and summaries only.

## Protocol fixed before training

**Question.** With the original objective and optimizer settings, does a smaller amount of safety-based branching produce a sustained advantage after an initial decline? The earlier [combined run](JOINT.md) continued for 2,000 updates. It also changed the reset distribution and used stronger branching.

### Training budget and evaluation

Start both arms at the same verified 53,000 policy and optimizer. Each arm makes 6,000 further updates with two workers, 4,096 environments per worker, 32 transitions per rollout, five passes and four minibatches per pass. The budget per arm is 1,572,864,000 simulator actions. Both arms use seeds 66 and 67, the same training catalogs, material arrays, initial assignments and uniform task and within-task reset probabilities. Seeding is paired, but trajectories can diverge immediately. There is one training trajectory per arm.

Use the original assembly reward, auxiliary terms, γ = 0.995, GAE λ = 0.9, entropy coefficient 0.006 and target KL of 0.01. Train for up to 350 actions per episode without the evaluation cap and bootstrap pure training time limits. Both arms use the [full PPO loss](COVERAGE.md), including every step in each pass. Ordinary uses all ones. Both retain the installed observation and advantage normalization. The [unit test](test_weighted_ppo.py) checks the unit reduction against the installed PPO update, including parameter changes, optimizer state and the random stream.

Measure the start and both arms every 1,000 updates on the same validation8741 bank. Use stochastic actions, the 0.9 execution cap and at most 375 actions. There are 4,096 trials per task and 20,480 in total. A clean success requires assembly without a safety failure. Every comparison checks identical initial slots and observations. A model is released only after all contributing trajectories clear the solver check. Each point reports the seven-joint average action standard deviation, gripper deviation and actual proportion of arm actions exceeding the cap.

### Branch allocation

Only the treatment arm can split. The [fixed three-class model](CAUSES.md) provides the safety score, independent of the learner. There is no action selection by this model. The [allocation code](light_split.py) inspects active states every eight actions on each worker and within each task. For each inspection, let n count states with positive age and weight 1 or 1/2.

1. Select up to floor(n / 100) high scores, prioritizing higher scores. Assign each selected source two children, including the continuing source.
2. Among the first floor(n / 400) ranks, a unit-weight source may receive four children instead. A half-weight source can only split into two. A terminal leaf weighs at least 1/4, so any one reset can have at most four leaves. These limits apply across repeated inspections.
3. Each extra copy needs a separate group of four previously untouched unit-weight lanes. Take these from the lowest scores outside the upper one percent within the task. Allocate two-way splits first. Use remaining groups in pairs for four-way upgrades in rank order. If even two-way capacity is short, only the highest-ranked requests are served.
4. Within each low group, replace one lane uniformly at random using an independent generator seeded with the worker seed plus 820,000. The other three each receive 4/3 and remain ineligible for further branching. Every low lane has expected surviving weight (3/4)(4/3) = 1. Each source divides its own weight equally. The runtime checks mass in integer twelfths and the learner uses floating point weights.
5. The copy receives the source state, history, materials, elapsed episode time and original reset identity. It samples its own future actions. Before replacing an unfinished trajectory within a rollout, [bootstrap its last step](branch_bootstrap.py) from its original state. Its interruption is never counted as a failure. Earlier transitions retain the weights they had at collection.

Both ordinary and split trials use the same base reset probabilities. Conserving conditional mass at a split does not imply that the complete PPO gradient is unbiased. Rollout normalization, clipping, value approximation, common histories and a changing policy still matter.

### Reading the curve

The primary series are the equal-task success rate and the same-budget difference between the split and ordinary arms. Also compare each point with the starting policy. Use 5,000 paired resamples of initial slots within task for descriptive 95% intervals. Repeated occurrences of the same slot move together, and the same resample is applied across all checkpoints in each contrast. These intervals omit training variation and are pointwise. They do not correct for choosing a peak after seeing the trajectory.

Keep both arms running through 6,000 updates regardless of an early validation decline. Average the 5,000 and 6,000 points and subtract the average of the 3,000 and 4,000 points. Apply this contrast to the split success rate and to its advantage over ordinary. If both changes are within ±0.2 percentage points, mark the curve provisionally level. If either improves by more than 0.2 points, plan another 2,000 updates per arm. Otherwise record continued decline. This scheduling rule does not test equivalence or prove convergence. A rising advantage can result from a falling ordinary curve. Report the absolute rates as well.

The [curve script](light_curve.py) reports a decision only after both arms have at least six paired observations. If the study is extended, repeat the decision only after two more matched points. At eight points compare the 7,000–8,000 mean with the 5,000–6,000 mean. An odd final point stays visible on the plot but does not enter a new decision until its partner is measured. The [training audit](light_report.py) verifies the optimizer, catalogs, per-weight counts, replacement records and actual failure coefficients. The earlier 36-update checks use separate seeds 966 and 967 and are excluded from the production budget.

## Additional comparisons specified before the first validation

The [history analysis](light_history.py) compares the last two matched success rates, averaged, with the first 1,000-update reading. It does this for the split arm, the ordinary arm and their difference. Each contrast combines outcomes on the same trial before estimating a pointwise paired interval. This addresses whether the first reading missed a later recovery.

For a separate look across the whole curve, pair all checkpoints with the same starting slots in each of the 5,000 resamples. For each resample compute both the split-minus-start and split-minus-ordinary differences at every measured post-start point. Subtract the observed differences and retain the largest absolute deviation, in percentage points. The 95th percentile of these maxima, rounded up to an observed order statistic, gives a common half-width around each estimate. This approximate simultaneous band accounts for inspecting those two series together at the reported length. It excludes training variability, repeated decisions to extend, other metrics and earlier configuration selection. It does not affect the scheduling rule.

## Reproduction

Use the pinned Isaac Lab simulator with the [two-worker setup](JOINT.md#reproduction). Keep raw logs, validation records, classifier weights and policy checkpoints outside the repository. From the log directory, set `a` to this source folder and `root` to the bulk data directory containing target20, rollouts and validation8741.

1. Set `NIST_REWARD=five-official`, `NIST_CAP=0`, `NIST_LIGHT=1`, `NIST_PPO_REDUCTION=loss`, `NIST_CONTINUE` to the verified 53,000 policy and `NIST_RISK_PREFIX` to the StableScale20 prefix for the catalog diagnostic. Leave the RJ45 quota override, combined reset proposal, half-run option and alternative probe policy unset.
2. Use a fresh `target20/longCheck` for 36 updates with seeds 966 and 967. Copy the rank catalogs from checkA. For production use a fresh `target20/longRun`, the runA catalogs for workers 66 and 67 and 6,000 updates. Set `NIST_TARGET_DIR` to the appropriate directory. Both arms of the same length share only the immutable catalogs. They retain their own draw and coverage records.
3. Use `NIST_RISK_MODE=control` for ordinary, with the split classifier and split audit unset. For limited splitting set `NIST_RISK_MODE=tree`, `NIST_BRANCH_CAUSE` to StableEqual20.pt and `NIST_SPLIT_AUDIT` to the training directory’s tree-36 or tree-6000 prefix. The scalar output used for splits is the three-class model’s safety probability.
4. Run the [trainer](train.py) with two synchronized workers of 4,096 environments. The short log stems are `smokeLongControlA` and `smokeLongLightA`. The production stems are `LongControlStableA` and `LongLightStableA`. Use the same 53,000 checkpoint for all four initializations.
5. Follow the [fixed evaluation protocol](README.md#evaluation-protocols) for each verified checkpoint at 54,000 through 59,000 in increments of 1,000. Write results with the production stem and checkpoint number separated by a hyphen. The log stem adds the prefix `quick-`. Do not run the training sampler or update optimizer parameters during evaluation.

Run the following checks with CPU execution.

    export CUDA_VISIBLE_DEVICES=""
    ./pyfast "$a/test_light_split.py"
    ./pyfast "$a/test_branch_transition.py"
    ./pyfast "$a/test_weighted_ppo.py"
    ./pyfast "$a/test_light_report.py"
    ./pyfast "$a/test_light_curve.py"
    ./pyfast "$a/test_light_history.py"
    ./pyfast "$a/test_light_training.py"
    ./pyfast "$a/light_report.py" "$root/target20" control 36 > lWarmC.json
    ./pyfast "$a/light_report.py" "$root/target20" tree 36 > lWarmT.json
    ./pyfast "$a/light_report.py" "$root/target20" control 6000 > lMainC.json
    ./pyfast "$a/light_report.py" "$root/target20" tree 6000 > lMainT.json
    ./pyfast "$a/light_curve.py" "$root/validation8741" 6 6 > longCurve.json
    ./pyfast "$a/light_plot.py" longCurve.json longCurve.png
    ./pyfast "$a/light_history.py" "$root/validation8741" longCurve.json > longHistory.json
    ./pyfast "$a/light_training.py" "$root/target20" longCurve.json > longTraining.json
    ./pyfast "$a/test_light_timing.py"
    ./pyfast "$a/light_timing.py" "$root/validation8741" longCurve.json > longTiming.json

The last two arguments to the curve script give the numbers of evaluated 1,000-update points for the split and ordinary arms, respectively. For a partial review use the available prefixes. The zero point always comes from the verified starting policy. The [training summary](light_training.py) requires both completed runs. It checks that both start on the same catalogs and initial observations and links training counts to every evaluated checkpoint.

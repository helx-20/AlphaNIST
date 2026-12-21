# Five-task continuation with the upstream reset sampler

## Comparison design

All new training runs start with the same verified model and optimizer at 53,000. The model before the fork had been trained with extra RJ45 sampling. Only the continuation returns to the upstream reset score on the existing five tasks. The full upstream benchmark has 20 variants.

- Keep the upstream binary task reward and its original auxiliary terms. Use 350 steps, no extra execution cap, two synchronized 4090s with seeds 66 and 67, and 4,096 environments per rank. A run has 1,000 updates of 32 steps, or 262,144,000 environment steps.
- Leave `NIST_RJ40` unset. Both ranks verify that the actual sampler uses `BalancedVariantScore` on seven reset labels and five variants. Each variant receives about 20% of resets. Longer tasks can still consume more than 20% of the steps. The sampler remains adaptive within tasks.
- Use the frozen StableScale20 checkpoint (819,200 episodes, 10,756 failures), trained with all steps in failed episodes labeled positive. The ordinary arm only probes it at startup and keeps the original PPO minibatch permutation. No method changes action selection.
- Compare at index 54,000 on validation8741 with eight matched random seeds and 4,096 episodes per task. This evaluation uses a 0.9 execution cap and a 375-step horizon. A safety termination overrides success. Discard entire solver-fault episodes. In training, solver faults invalidate pending updates.
- Each training worker builds its own 8,192-slot catalog. Even with identical seeds, the aggregate training slot counts differ. In task order the balanced ordinary run has 3,274, 3,103, 3,220, 3,427 and 3,360 slots. The split run has 3,285, 3,094, 3,220, 3,402 and 3,383. The training runs do not follow matched trajectories.
- Interval estimates pair the same initial slots within task across checkpoints using 5,000 bootstrap draws. They describe validation variation for the trained checkpoints. Each training arm has only one trajectory.

## Fixed-bank results

Each task has 4,096 valid trials, for a total of 20,480. All comparisons in [balanced20.json](balanced20.json) check identical initial observations and reset slots. For the old 40% quota, see also [dualCheck53.json](dualCheck53.json).

| Model | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 | Clean successes | Five-task mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start at 53,000 | 98.78% | 99.05% | 99.39% | 99.39% | 96.78% | 20,209 | 98.68% |
| Ordinary, RJ45 at 40% | 98.66% | 98.90% | 99.58% | 99.44% | 97.19% | 20,225 | 98.75% |
| Ordinary, balanced | 98.75% | 99.12% | 99.37% | 99.44% | 96.07% | 20,183 | 98.55% |
| Split, balanced | 98.24% | 99.00% | 99.00% | 99.51% | 96.07% | 20,145 | 98.36% |

The balanced ordinary run had 26 fewer successes than the start, a change of −0.127 percentage points [−0.355, +0.099]. It had 42 fewer successes than the 40% RJ45 continuation, a change of −0.205 [−0.431, +0.023]. RJ45 accounted for 46 fewer successes on its own, or −1.123 points [−1.896, −0.343]. The other four tasks together gained four successes. Each comparison uses one training run per arm.

The balanced ordinary run completed 3,642,784 episodes, split 20.01%, 20.02%, 19.99%, 20.01% and 19.97% in the table's task order. It collected 129,594 failures (4.944 per 10,000 steps). The earlier ordinary arm completed 3,249,152 episodes with 128,458 failures (4.900 per 10,000 steps). In the balanced run, every one of the 129,594 failure terminals entered all five PPO epochs exactly once per epoch. Neither training run had a solver fault.

The split run finished 38 successes below ordinary balanced training (−0.186 percentage points [−0.438, +0.064]) and 64 below the 53,000 start (−0.313 [−0.545, −0.081]). Both balanced runs had 3,935 RJ45 successes. The validation interval for split versus ordinary spans zero. Increased raw failure yield did not translate into a higher observed validation mean. No solver-fault episode was excluded.

## What one split costs

On each rank, before the first action of each rollout after the first, rank active unit-weight lanes with age above zero within task. Select the highest tenth and pair each source with two low-scoring lanes from the bottom fifth. Overwrite one low-scoring lane chosen uniformly and keep the other. The two descendants each have weight 0.5 and the survivor has weight 2. Resets return to weight 1. The split can occur only once per lineage. Weighted PPO draws use the recorded step weights after GAE. Normalization and the reset monitor still observe the altered sample population.

A discarded lane has already consumed a prefix of steps. Its overwritten episode produces no terminal outcome. A branch can also take many steps to finish. Compare failures per 10,000 actual steps alongside failures per completed episode. If D is completions, F is failures and S is total training steps, the yield is `10,000 × (D/S) × (F/D)`.

`SPLIT_BUCKETS` is an array indexed by weight (0.5, 1, 2), task (large gear, 16 mm peg, 12 mm peg, 8 mm rod, RJ45) and count (steps, completions, failures). Each step uses its weight before the simulator advances. A prefix before intervention stays in the unit bucket, even if its terminal step falls in another bucket. The bucket counts exclude the checkpoint verification tail.

For each event the rank-local file stores the completed step count, task, source age, overwritten age, survivor age and the three scores in that order. The three ending codes are `2 × terminal step + failure` for the source, copy and survivor. Zero indicates a suffix still running at the budget cutoff. The audit reconstructs duration, censoring, completion and failure counts separately for each task and 100-update window. The paired table has source failure on rows and copy failure on columns, ordered as success then failure.

For the conditional estimates keep a split only if its entire possible remaining horizon fits before step 32,000, regardless of the two outcomes. Split status is sampled after the preceding step. A source that fails within k further actions enters the positive set. Compare its sibling's k-action failure risk with the risk given that the source did not fail within k. An additional subset requires failure strictly before the 350-action limit. Flags at the final step cannot distinguish a simultaneous safety termination from a timeout in the training log. Both descendants see continued policy updates.

For a retrospective check of threshold specificity, rank selected sources separately at each actual split by task and worker. Report all, the top half and the top tenth, rounding to the nearest count with at least one source per nonempty group. Apply the full follow-up rule after ranking. This comparison measures timing among the observed sources. A change in the number of branches would alter future rollouts.

The accounting section gives three ways to check the same raw failure difference against the balanced ordinary continuation. In each expression c denotes the control and m the method. The terms in different rows should never be added together.

| View | Terms, in failures |
|---|---|
| Completion volume | (D_m − D_c) × F_c/D_c + D_m × (F_m/D_m − F_c/D_c) |
| Task mix | For each task, multiply the change in its step count by its control failures per step, then add its change in failures per step times its method step count. Sum over tasks. |
| Split weights | With weighted steps W, weighted failures G and control failures per step r, the difference is (F_m − G) + (W − S) × r + (G − W × r). |

The last row uses the logged pre-action weights. Raw minus weighted failures equal half the failures on the two branches minus failures on the surviving low-risk suffix. The same identity holds for steps. The audit checks each decomposition against the measured change. These identities describe realized counts. They cannot recover the outcomes of the overwritten lanes. Count a pair of failed siblings once to measure separate failed lineages. Lineages can still come from the same initial slot. PPO appearances count every presentation of a failure terminal across the five optimizer epochs.

### Which failures reach PPO

For each method update, `RISK_TRACE` logs raw failure terminals, presentations over all five epochs, distinct terminal transitions retained, and the conditional expected number of presentations for one epoch. On rank j, with n transitions before resampling, the conditional expectation is n × Σ(weight × failure) / Σ(weight) for that rank. Sum the two expectations. The five epochs reuse a single index sequence. Report the number of distinct retained transitions once. A repeated transition in PPO differs from a new stochastic branch in the simulator.

For the ordinary arm, the unweighted permutation presents each failure once per epoch. Only the 100-update log gives its exact clean-failure count. The per-update binary success count includes some simultaneous safety failures. Subtract binary successes from completions in each update and then allocate the known number of ties within each block. Adding each tie to the smallest current count minimizes the sum of squares. Assigning all ties to the largest count maximizes it. This gives conservative bounds on the population coefficient of variation (standard deviation divided by mean). Show the last 900 updates separately to reduce sensitivity to the synchronized start. These count summaries do not estimate gradient variance, contribution from earlier steps or learning progress.

## One split under adaptive training

**Raw yield before PPO resampling was 1.321× ordinary continuation**, 171,129 versus 129,594 failures over 262,144,000 steps per arm. Large gear contributed 40,314 of the 41,535 additional failures (97.1%). Of its 68,361 failures, 60,559 occurred at unit weight, 7,424 on descendants and 378 on low-score survivors. The arms generated different training catalogs and adapted to different outcomes, so a causal effect of copying cannot be inferred. Outside gear, counts were 102,768 versus 101,547 (1.012×). Normalizing by each arm's own non-gear steps yields 4.314 versus 4.344 failures per 10,000 steps.

| Task | Ordinary failures | Split failures | Ordinary per 10k | Split per 10k | Split weighted failures | Per 10k weighted steps | Presented per PPO epoch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Large gear | 28,047 | 68,361 | 9.875 | 28.559 | 65,027 | 29.765 | 75,055 |
| 16 mm peg | 25,728 | 19,894 | 4.935 | 3.789 | 16,119.5 | 3.513 | 18,662 |
| 12 mm peg | 15,687 | 17,250 | 2.797 | 3.120 | 14,082.5 | 2.884 | 16,177 |
| 8 mm rod | 17,080 | 17,977 | 3.663 | 3.854 | 13,747 | 3.399 | 15,848 |
| RJ45 | 43,052 | 47,647 | 5.457 | 5.688 | 36,095 | 5.165 | 41,471 |
| All | 129,594 | 171,129 | 4.944 | 6.528 | 145,071 | 6.394 | 167,213 |

Split completed 3,106,008 episodes, down 14.7% from 3,642,784. Failure per completion rose from 3.558% to 5.510%. At split volume, the higher failure rate accounts for +60,631 failures. Fewer completions at the ordinary rate account for −19,096. These are arithmetic decompositions. The initial PPO batch in both arms used the upstream random episode clock, so some first episodes had shorter horizons.

| Segment (weight) | Steps | Completions | Failures | Per completion | Per 10k steps |
|---|---:|---:|---:|---:|---:|
| Both descendants (0.5) | 97,436,064 | 1,061,662 | 60,078 | 5.66% | 6.166 |
| Unit weight (1) | 151,252,036 | 1,512,546 | 107,070 | 7.08% | 7.079 |
| Low-score survivor (2) | 13,455,900 | 531,800 | 3,981 | 0.75% | 2.959 |

The 532,016 overwritten lanes had consumed 30,801,969 actual prefix steps. For initial episodes the simulation clock can begin above zero. Limiting each age to the elapsed training steps removed 155,622 artificial steps from 1,037 overwritten prefixes and 124,081 from 795 source prefixes. Among 530,600 fully observed pairs, both failed 10,078 times. Counting a pair of failed siblings once leaves 161,051 failed lineages, including observed failures with an unfinished sibling. The copy failed 33.64% of the time given source failure, versus 4.00% given source success. Siblings share a prefix and can receive different actions.

### Timing after a real split

The following results use the 526,846 events with full possible follow-up. Column three conditions on a source failure within k actions and column four on no such failure. Column six restricts the source failure to before the horizon.

| k | Sources failing by k | Copy fails by k given source does | Copy fails by k given source does not | Copy fails eventually given source fails by k | Same, source before horizon |
|---:|---:|---:|---:|---:|---:|
| 5 | 2,335 | 40.77% | 0.25% | 47.49% | 47.22% |
| 10 | 3,960 | 37.22% | 0.45% | 43.03% | 42.71% |
| 20 | 6,287 | 33.74% | 0.77% | 38.40% | 37.89% |

Of the 52,871 highest-ranked tenth of selected sources within inspection and task, 6,000 failed eventually, 4,069 of those at the horizon. Just 290 failed within five actions (0.55%). Across all 526,846 selected sources, 29,863 failed eventually and 2,335 failed within five actions (0.44%). This ranking conditions on the realized rollout and cannot predict the dynamics of another allocation rule.

### Failure terminals after resampling

The relative step effective sample size was 85.59%. The 145,071 weighted failure terminals and 226,881,868 weighted steps correspond to 6.394 per 10,000 weighted steps. Per epoch, PPO presented 167,213 failure terminals (conditional expectation 167,478), including 145,784 distinct transitions and 21,429 repetitions. Another 25,345 observed failure terminals received no draw. Ordinary PPO presented 129,594 distinct failure terminals once each per epoch. The split weights correct the individual interventions conditional on the adaptive population. They do not target the validation reset distribution.

Over 1,000 updates the coefficient of variation was 21.05% for raw split failures, 23.12% for failure presentations per epoch and 23.85–25.17% for ordinary PPO. Over the last 900 updates the corresponding values were 16.38%, 18.41% and 14.75–15.81%. The apparent ordering depends on inclusion of the startup period.

## Retrospective replay design

Freeze model 53,000 and run the same uncapped training physics and adaptive reset sampler without optimizer updates. Use 2,560 lanes, a fresh catalog, seed 512500, 700 warm-up steps and a 640-step observation window. Check the catalog against both evaluation banks and all 22 classifier training, validation and diagnostic catalogs.

For a failure on action L of its episode, the state with lead k is the state before action L−k+1, after L−k completed steps. Keep every eligible failure for k = 5, 10 and 20 separately. Report the common subset reaching 20 actions to separate timing from changes in which episodes qualify. Include age zero in the main replay but exclude it from the split trigger. Where possible, draw one other active lane uniformly from the same frame with identical task and age, without looking at its outcome.

Preserve asset state, mesh variants, friction, solver warm start, action history, observation history, sampled slot and elapsed time. Each state receives 30 stochastic continuations, keeping the original horizon. For a failure source, also replay the original k commands twice in assigned parallel lanes and once at its original world position. Exact agreement requires the same termination step and all final flags. Moving a state can change the simulated trajectory even when commands match. These probes measure recurrence under this implementation and cannot establish a mathematical upper bound.

For each state separately, count a repeat either by its source lead k (at most k executed actions) or by the end of the remaining episode. The first metric measures immediate recurrence. The second also counts a later failure for any reason. A state with at least 90% repeats has at least 27 failures in 30 valid attempts when there are no exclusions. The high-risk subset uses the exact active-lane ranking at that frame, even on frames where the training schedule would skip inspection.

The post hoc playback sensitivity also describes states that matched the original terminal time and flags under both command replays, with or without also requiring an original-position match. Conditioning on replay agreement can select states with more predictable outcomes.

The 95% intervals for mean recurrence resample original reset slots with replacement 5,000 times, keeping all records and their matched controls together. The record-weighted mean gives each failure state the same weight. The equal-slot mean first averages over all qualifying states for each observed failed slot. Each bootstrap draw recomputes both means, with separate intervals also for matched differences. Neither weighting represents the entire initial-state catalog. These intervals omit training randomness and simulator-copy uncertainty. The last-k-step coverage diagnostic recomputes the within-task high decile on the unchanged stream at intervals of 32, 8 or 1 step. A hit requires at least one eligible pre-action state in the selected decile. This is retrospective coverage. An actual intervention changes subsequent states, weights and the set of eligible lanes.

## Frozen replay on the adaptive sampler

[Adaptive replay results](forkMainSummary.json) cover 20,028 completions in 1,638,400 observed steps. There were 2,043 failures, including 1,660 safety terminations and 383 timeouts without a safety flag. Only 53 distinct initial slots produced these failures. There were no solver faults in the observation stream or replay. The tables classify the source by its original failure cause. A replay failure can have any cause. Each eligible source contributed 30 fresh continuations. Only sources with an available peer enter the second table.

| Lead | Safety sources | Failed within lead | Equal-slot mean | All 30 failed within lead | Failed by episode end | Timeout sources | Timeout group failed within lead |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 901 | 25.01% | 13.17% | 12 | 31.09% | 383 | 99.89% |
| 10 | 801 | 22.87% | 9.35% | 11 | 29.77% | 383 | 99.77% |
| 20 | 635 | 22.71% | 6.04% | 2 | 30.43% | 383 | 99.62% |

| Lead | Matched safety pairs | Source | Same-task, same-age peer | Difference in points [95% interval] | Equal-slot difference [95% interval] |
|---:|---:|---:|---:|---:|---:|
| 5 | 847 | 24.22% | 4.55% | +19.68 [+8.20, +28.17] | +11.00 [+6.76, +15.91] |
| 10 | 758 | 22.01% | 5.13% | +16.88 [+5.42, +25.05] | +6.31 [+3.35, +9.69] |
| 20 | 597 | 22.22% | 6.12% | +16.10 [+0.74, +24.73] | +2.86 [+0.81, +5.18] |

At lead five, 381 of 383 timeout sources yielded 30 failures in 30 attempts. For the 901 safety sources, the count was 12. For matched safety sources the 5.33-fold ratio compares the probabilities of failure within the next five actions, conditional on knowing the original outcome. It does not measure a training-wide gain or a ceiling.

On the 635 safety episodes reaching all three leads, eventual failure was 35.68%, 33.00% and 30.43% at leads 5, 10 and 20. The paired lead-5 minus lead-20 difference was +5.25 points [+2.92, +10.96]. Long timeouts make up a larger fraction at longer leads, so pooling all causes across different eligible sets can obscure this pattern.

With inspection every 32 actions on the unmodified stream, 156 of 1,660 safety failures had an eligible opportunity within their last five actions. Only 10 entered the top tenth there. Checking every 8 actions yielded 27 hits, and every action yielded 47. These counts ignore earlier interventions. The state at exactly lead five was in the top tenth for 34 of the 879 active safety sources. Their five-action recurrence was 47.55%, compared with 24.42% for the remaining 845. These rates condition on a future failure in the source stream.

**Sensitivity to repeated starts.** Gear slot 1944 produced 698 contact failures. Its longest episode took five actions, so only five of those failures enter lead five. Removing it changes safety recurrence within five actions from 25.01% to 24.92%. Slot 4360 supplied 289 safety records at every lead. Excluding it instead gives 14.14%, 11.14% and 6.73%. Removing both gives 13.92%, 11.14% and 6.73%. These are post hoc calculations with no change to training or the primary estimates.

**Replay fidelity.** At the original position, the original action sequence reproduced terminal time and flags for 704/901, 553/801 and 382/635 safety sources. Across all 1,284 lead-five sources, 186 were still active at the end of original-position playback and 10 ended earlier. At assigned replay positions the safety matches were 1,336/1,802, 1,041/1,602 and 734/1,270. The 566 lead-five safety sources matching all three playbacks had 28.45% recurrence within five actions. Immediate maximum state error was zero at original positions and below 0.000002 at assigned positions. The simulated trajectory can still diverge under identical commands.

## Frozen replay with uniform starts

[Uniform replay](forkUniformSummary.json) reuses the adaptive panel's 8,192-slot catalog. All 5,900 saved material comparisons matched. Draw a task with probability 0.2 and then a slot uniformly within that task, with replacement. Both streams use the same uncapped 53,000 policy, 350-step horizon, 700 warm-up steps, 2,560 lanes and 640 measured steps. No online branching or policy update occurs during collection. Their trajectories diverge after the reset rule changes.

| Reset rule | Completed | Failures | Failures per 10,000 steps | Distinct failing slots | Most failures at one slot |
|---|---:|---:|---:|---:|---:|
| Upstream adaptive | 20,028 | 2,043 | 12.469 | 53 | 698 |
| Uniform within task | 26,302 | 443 | 2.704 | 356 | 5 |

The adaptive stream yielded **4.61 times as many failures** over the same 1,638,400 steps. It covered only 15% as many distinct failing slots. The two recurring gear slots, 1944 and 4360, account for 987 adaptive failures and two uniform failures. Subtracting those counts leaves 1,056 versus 441 (2.39×) over the original equal budgets. This sensitivity analysis does not reallocate the steps they consumed. These are two streams on one catalog. The ratio neither measures a branching benefit nor compares training with the capped 15-second validation.

The uniform stream produced 371 safety failures and 72 other timeouts. The same replay protocol yielded 1,747 saved states including peers, with no exclusions. The maximum absolute state discrepancy on insertion was 1.91e−6. In the original lane, replaying recorded actions for the final five steps reproduced the flags and timing in 202 of 308 safety cases. This limits exact counterfactual interpretation.

| Lead | Safety sources | Failed within lead | Equal-slot mean | All 30 failed within lead | Failed by episode end | Timeout sources | Timeout group failed within lead |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 308 | 12.91% | 9.86% | 7 | 19.99% | 72 | 98.98% |
| 10 | 273 | 10.15% | 7.54% | 5 | 16.31% | 72 | 99.21% |
| 20 | 217 | 3.72% | 3.42% | 0 | 8.68% | 72 | 98.47% |

| Lead | Matched safety pairs | Source | Same-task, same-age peer | Difference in points [95% interval] | Equal-slot difference [95% interval] |
|---:|---:|---:|---:|---:|---:|
| 5 | 285 | 13.36% | 0.08% | +13.27 [+9.41, +17.55] | +9.98 [+7.64, +12.51] |
| 10 | 250 | 10.60% | 0.20% | +10.40 [+6.50, +14.86] | +7.58 [+5.45, +9.87] |
| 20 | 197 | 3.28% | 0.44% | +2.84 [+1.40, +4.65] | +2.47 [+1.34, +3.68] |

At five steps, 1,142 of 8,550 fresh continuations of hindsight-selected safety cases failed by the lead, compared with 7 of 8,550 matched peer continuations. The small peer count makes a ratio unstable. Only 5 of all 371 safety failures crossed the high threshold at an eligible 32-step inspection in their final five actions. Even with every-step inspection the count reached 99 of 371. Selection by observed future failure is unavailable online.

### Large gear contact check

[First-step force measurements](gearCheck53.json) use the official contact term before auto-reset and verify its threshold against peak contact force. Each condition reuses all initial observations and materials. Each group contains 640 lanes. Peers use the same reset label and cover 326 and 127 distinct slots respectively. The action interventions apply only to this diagnostic.

| Action on first step | 1944 over 50 N | Median force (N) | Same-label peers over 50 N | 4360 or its peers over 50 N |
|---|---:|---:|---:|---:|
| Policy | 181 | 47.55 | 2 | 0 |
| Arm command zero, policy gripper | 314 | 49.95 | 2 | 0 |
| Arm command zero, open command | 334 | 50.11 | 2 | 0 |
| Arm command zero, closed command | 213 | 48.64 | 2 | 0 |

Slot 1944 (start_assembled) frequently approaches or crosses the threshold even with a zero arm command. A zero command still permits physical motion. This test cannot establish overlap at reset, a simulator defect, or absence of a policy effect. Slot 4360 (start_pick) had no first-step contact failure. Its original 289 contact failures occurred later. All these contact outcomes remain in the count. Slot IDs apply only within this catalog.

For this run set `FORK_UNIFORM_REFERENCE` to the adaptive panel, `FORK_ROLLING=1` and `FORK_GEAR_CHECK=1`. Use a separate empty output directory and the same seed and collection settings as the reference.

## Reproduction

Use the pinned Isaac Lab runtime and environment setup from [README.md](README.md). The matched training command takes `NIST_REWARD=five-official`, `NIST_CAP=0`, `NIST_CONTINUE` pointing to the verified start, `NIST_RISK_PREFIX` pointing to StableScale20 without the extension, and `NIST_RISK_MODE` set to `control`, `split` or `guided`. For splitting, set `NIST_SPLIT_AUDIT` to a fresh prefix ending in `balanced20/pairs-1000`. Start two distributed workers, each with `--distributed --num_envs 4096 --max_iterations 1000 --seed 66 --run_name five_4096_0`.

Run `balanced_report.py VALIDATION_DIR control split` from the directory containing stable.path, the previous dualStableA.log and the new balancedStableA.log and splitBalancedStableA.log. An optional final `guided` argument includes guidedBalancedStableA.log. The script verifies the stored checkpoint and evaluation bank hashes, slot pairing, training totals and split event files.

For the independent replay use a single visible GPU, `MODEL` set to the frozen start, a new `FORK_DIR` under the bulk balanced20 directory, `FORK_SEED=512500`, `WARMUP=700`, `FORK_TICKS=640`, `LANES=2560`, `NIST_CAP=0` and `FORK_ROLLING=1`. Run `fork_probe.py`, then `fork_report.py FORK_DIR`. The rolling replay fills available lanes every 16 steps, checking that ongoing trials retain their state and solver warm start. Each new group gets 32 destinations. Only the first 30 stochastic continuations count for each group. The two extra destinations for controls are ignored. Raw states, action sequences, weights and simulator assets stay outside Git.

A sensitivity run uses a second directory and sets `FORK_UNIFORM_REFERENCE` to the original panel.pt. Use the same 8,192 slots, sample a task uniformly, then sample a slot uniformly within that task at every reset. Explicit slot requests are checked against the actual assigned IDs. The two streams share a catalog but their trajectories are unpaired. Separately remove each of the two most frequent large-gear failure slots from the adaptive panel and both together for a post hoc sensitivity analysis. This leaves the primary estimates and training unchanged.

Set `FORK_GEAR_CHECK=1` on that second run for a one-action diagnostic on these two gear slots and random peers sharing the same task and reset label. Each of the four groups has 640 simulated lanes. Reuse the lane assignments, materials, identical reset observations and policy random seed in each condition. Record the maximum held-to-fixed contact force per lane before automatic reset and check it against the simulator's 50 N termination flag. Zero arm command means zero relative command. The gripper interprets zero as open.

## What the classifier learned from

The 819,200 training episodes contain 10,756 failures. Assigning the final label to every decision gives long episodes more training examples. Among 1,230,294 positive steps, 789,750 (64.19%) come from 2,106 timeouts, which account for 19.58% of failed episodes. Only 39,916 positives (3.24%) fall in the last five decisions of the 8,650 safety failures. This counts all available decisions for failures shorter than five. The fraction rises to 10.85% in the last 20 decisions. Safety failure here means an abnormal joint velocity, excessive contact force or an out-of-bounds termination, including when success also fired.

| Task | Timeouts among failures | Timeout share of positive steps | Final five steps of safety failures among positive steps |
|---|---:|---:|---:|
| Large gear | 2.90% | 39.50% | 15.25% |
| 16 mm peg | 23.21% | 68.93% | 2.87% |
| 12 mm peg | 27.28% | 71.69% | 2.40% |
| 8 mm rod | 24.11% | 74.29% | 2.95% |
| RJ45 | 23.28% | 61.35% | 2.53% |

This is a count of the labels available to the classifier. It does not measure gradient influence or establish the effect of changing labels. Run `failure_labels.py PREFIX` with StableScale20 to reproduce [failureLabels20.json](failureLabels20.json). The count audit matches episodes, failures, steps and failed steps against the model metadata for every task.

## Timing on held-out trajectories

A source can be high risk and still be many steps from its terminal outcome. For a controlled comparison, score the exact same 20,480 frozen diagnostic episodes with both classifiers. They contain 249 safety failures and 56 other failures by timeout. Use the separate 20,480-episode classifier validation catalog to set two fixed thresholds within each task over active, non-reset decision steps. Approximate the selected and discarded groups using the top 10% and bottom 20%, respectively. Repeat with thresholds at 1% and 2%. The tables use the larger classifier unless stated otherwise.

For period P, give each episode all P possible alignments with the next inspection, with equal weight. Only the first threshold crossing at an inspection can use the episode. A first low crossing disqualifies the episode because the overwritten lane disappears and the survivor has weight 2. The table divides counts of failure episodes and alignments by all 305 × P failure alignments. The opportunity and high-score columns ignore prior interventions. The last column of this sequence enforces the one-intervention rule.

| Inspection period | Opportunity in final 5 actions | Above high threshold there | First intervention is high there | Eventual failure among selected sources | Mean remaining actions |
|---|---:|---:|---:|---:|---:|
| 32 | 14.17% | 4.64% | 1.77% | 4.48% | 88.3 |
| 8 | 56.68% | 18.57% | 3.93% | 3.26% | 83.0 |
| 1 | 96.39% | 37.05% | 7.54% | 2.94% | 79.9 |

At period 32, the first high intervention occurs during the final 10 actions of 3.24% of failures, or during the final 20 actions of 5.58%. The change in the 10-action fraction from the 409,600-episode classifier is −0.29 percentage points [−1.01, +0.41]. The interval resamples 263 distinct failed slots 5,000 times with paired trajectories and fixed thresholds. The 32 alignments are dependent counterfactuals for each episode.

Tightening the high threshold to the top 1% at period 32 raises eventual failure among selected sources from 4.48% to 29.28%. However, **1,268 of the 1,366 selected failure alignments (92.8%) are timeouts**. Those selected timeouts still have 278 actions left on average. Safety failures per 10,000 selected suffix steps fall from 2.69 to 1.33. Increasing frequency or narrowing the selected group alone does not guarantee more near-term safety failures.

This diagnostic uses a capped 15-second policy, uniformly drawn starts within each task, fixed thresholds, no physical copies and no policy updates. Training uses adaptive starts and re-ranks the current unit-weight pool at every inspection. These estimates isolate the timing mechanism under the frozen approximation. They do not predict end-to-end training success. Run `trigger_clock.py OLD_PREFIX NEW_PREFIX OUTPUT.json` for [triggerClock53.json](triggerClock53.json).

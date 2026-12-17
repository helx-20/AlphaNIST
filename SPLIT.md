# Frozen-policy importance splitting

Two independent diagnostics follow the environment-only continuation experiment in [STATE.md](STATE.md). No PPO training is done in this stage. The actor and its Gaussian distribution remain frozen. Use the original 12,500-iteration checkpoint and the 6,400-training-episode state-only risk network from state_reset.py. Do not replace it with a network trained on the larger pool.

## Reproduce

From a completed STATE setup run the following. The first script uses the same reset-generation runtime as the old bank. Every rollout uses the 3.17 simulator.

    bash split_bank.sh
    bash split_data.sh
    source env317.sh
    python split_curve.py
    python split_curve.py --extra
    python -m unittest test_split
    bash split_sim.sh
    python split_report.py

Use fresh output directories. The additional 6,400 rows have a separate seed namespace. Check for duplicates against both old splits within task. The actor draws for the new supervised data and both simulation arms have separate seed namespaces. The two simulation arms share reset and action randomness indexed by task, slot and global tick for pairing. Descendants in different slots have independent innovations.

## Learning curve

Select 16, 32 and 64 training episodes per task and reset family, nested within each seed. The 128-per-cell version adds every new training episode. Train the same 1,110-input StepRisk classifier from scratch for 20 epochs at each size. Keep all positive steps, refresh 1% of negatives on each pass and correct the class odds. Report three training seeds on the same 3,200 diagnostic episodes. Larger sets get more optimizer updates at fixed epochs. The first frame, noninitial frames more than 10 steps before termination, and last 10 frames are reported separately. End time only defines analysis subsets. Whole-step AUC weighs long trajectories more heavily. The same 39 failed evaluation episodes recur across all fits.

## Weighted ensemble

Per task simulate eight independent groups of 16 slots for 375 decisions. Each group starts with unit mass per slot. Both the ordinary and splitting arms use exactly 960,000 transitions. Within each task, fresh starts sample the new pool uniformly with replacement. The target is the frozen policy on this empirical bank. This is a new diagnostic and differs from the original stratified one-pass test.

Before drawing actions, at each tick each group has a 35% chance to attempt one split. Use raw failure scores before the odds correction. Prefer the highest score among slots of weight at least 0.5, requiring score at least 0.5. Copy that state once and halve its weight between the two copies. Free a slot by merging the two lowest eligible scores at least 0.15 below the high score (strict gap), each with weight at most one. Both must share the high slot's first-episode status. If either candidate is unavailable, skip. This limits weights to [0.25, 2] by construction without clipping.

When merging masses a and b, keep the first state with probability a/(a+b) and give the survivor mass a+b. For arbitrary future conditional expectations f and g the expected contribution is (a+b)[a f/(a+b)+b g/(a+b)] = a f + b g. The split conserves the high state's mass exactly. Repeating these operations before sampling fresh policy actions preserves weighted expectations for a fixed policy and a fixed horizon. The simulator wrapper copies physical state, clock, gripper latch, previous command, observation history and task index. A completed episode is recorded before resetting its slot with the same weight. No trajectory history is used to select a future noise draw.

## Readouts

* The first episodes all finish by 375 steps. Their weighted terminal mass is exactly 16 per group. This gives a full-episode failure estimate, including timeouts. Since some episodes finish early, later resets use the remaining budget.
* The continuing-process metric is weighted failure events per 10,000 transitions. Its denominator is fixed. Dividing by the random number of completed episodes targets a different statistic.
* Raw failure counts and distinct failed episode starts indicate training opportunities. A start ID refers to a slot and birth tick. Repeated draws of the same bank entry can have separate IDs. Siblings share a prefix and cannot be counted as independent trials.
* The paired bootstrap resamples whole groups within each task. Variance ratios compare mean within-task group variances. Eight groups per task give limited precision. Weight ESS omits shared ancestry. No claim about unbiased PPO gradients follows from this simulation diagnostic.

The attempt count is reconstructed from the saved seed and the 35% decision coins. A skipped attempt can reflect either no eligible high state or insufficient low states. This run does not log these two reasons separately.

### Limits for future policy updates
A merged-away prefix has no observed terminal return. Mass conservation does not give the missing prefix an individual return target. A future learner must retain lineage and explicitly define those targets. Possible designs include a value bootstrap at the merge boundary (subject to value approximation error) or an estimator with continuation probabilities along each sampled lineage. Split suffixes must contribute to a shared prefix without double counting. This experiment evaluates the frozen simulator only.

## Data scale results

The new 6,400 training episodes contributed 76 failures and 314,999 steps. The combined set contains 159 failed episodes. On the fixed 3,200-episode diagnostic set the state-only score improved most near termination. The first-frame improvement from 6,400 to 12,800 was small.

| Episodes | All steps, mean ± seed SD | First frame | Noninitial, >10 steps left | Final 10 |
|---:|---:|---:|---:|---:|
| 1,600 | 0.467 ± 0.063 | 0.520 | 0.457 | 0.546 |
| 3,200 | 0.581 ± 0.059 | 0.482 | 0.584 | 0.568 |
| 6,400 | 0.643 ± 0.021 | 0.574 | 0.637 | 0.677 |
| 12,800 | 0.692 ± 0.015 | 0.583 | 0.677 | 0.794 |

[Fixed epochs](split_curve.json) use all positive steps and refreshed subsets of negatives. To control for training time, run python split_budget.py with env317.sh sourced. This comparison holds optimizer updates at 600 and batch size at 256. It concatenates shuffled passes before truncating to the update budget. [Matched updates](split_budget.json) give all-step AUC 0.648 vs 0.719, and noninitial early AUC 0.643 vs 0.706. These comparisons concern ranking, not probability calibration or learned policy success. They do not change the classifier already frozen for the ensemble comparison.

[Paired uncertainty](curve_interval.json) resamples entire positive and negative episodes separately 5,000 times, using common bootstrap draws for every fit. AUC uses all eligible step comparisons with half credit for ties. The matched-budget mean gain of 0.071 has a 95% interval of −0.011 to 0.157. Only 24 failed episodes contribute noninitial frames with more than ten steps remaining. Intervals condition on the fitted models, preserve outcome counts and omit training-set and retraining uncertainty. More data looks promising, but the size of the gain remains uncertain.

## Frozen ensemble results

[First run](split_results.json) recorded 7,164 splits in 21,036 attempts across 60,000 group decisions. Ordinary simulation completed 22,387 episodes with 226 failures. Splitting completed 19,632 episodes with 228 failure events from 223 distinct episode starts. Weight ESS averaged 0.738 of the slot count. Three ordinary-arm terminal events were marked numerically unstable, zero in the split arm.

Weighted failure events per 10,000 steps were 2.354 vs 2.174 (split minus ordinary −0.180, paired bootstrap interval −0.518 to +0.157). The first-episode estimates were 27/2,560 vs 18.25/2,560. Their difference of −0.342 percentage points had a bootstrap interval excluding zero. Only 17 of 160 paired groups differed on this endpoint. The policy was frozen in both arms. The observed difference is a diagnostic of estimator behavior, not an improvement in policy performance.

For an independent randomization on the same bank, run bash split_repeat.sh then python split_check.py in env317. Seeds start at 811930 instead of 701820. This additional run was prompted by the first-episode discrepancy. The check includes a descriptive comparison between independent ordinary arms, a pooled estimate and an approximate t interval from within-task group differences. Pairing two independent ordinary arms by index does not make them share randomness. One such comparison cannot establish interval coverage. The pooled results are exploratory.

### Independent repeat (811930)
See split_check.json. First-episode weighted failure difference (split minus plain)
was -0.093 pp in the repeat, -0.217 pp pooled (paired bootstrap 95% interval
[-0.464,+0.042] pp). The first run's interval excluding zero did not replicate.
Across 1.92M steps per arm, 483 vs 472 raw failures came from 463 vs 472
distinct starts. Weighted failures per 10k steps differed by -0.164
[-0.418,+0.103]. No clear enrichment or evidence of improved precision with
this frozen 6,400-episode scorer. This does not establish equivalence.

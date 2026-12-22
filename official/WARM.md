# Value warm-up before switching to failure costs

**After switching to a failure cost of one, the policy with a fitted value function achieved 95.083% success. A direct switch reached 80.498%, while ordinary continuation with the original reward reached 98.589%.**

![Calibration with the frozen policy and failure causes after continued training](warmSummary.png)

[中文图表](warmSummaryCN.png)

## Paired policy outcomes

| Model | Clean successes | Success | Safety | Timeout | Success by 350 | Mean successful actions | Arm SD | Grip SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Start | 20,209 | 98.677% | 206 | 65 | 20,205 | 62.72 | 0.516 | 1.574 |
| Original reward | 20,191 | 98.589% | 247 | 42 | 20,185 | 60.42 | 0.547 | 1.522 |
| Direct switch | 16,486 | 80.498% | 1,182 | 2,812 | 16,191 | 122.26 | 1.119 | 2.704 |
| Value warm-up | 19,473 | 95.083% | 636 | 371 | 19,401 | 99.92 | 0.882 | 2.478 |

The three continuations start from the same 53,000 checkpoint and each add 1,000 PPO updates or 262,144,000 simulator actions on two 4,096-lane ranks. The warm-up arm incurs the additional recording and supervised fitting costs below. The start row uses the original 53,000 checkpoint. The last two rows share the 0/−1 objective. The original-reward continuation keeps its auxiliary terms. Its reference is the earlier [TargetControlStableA run](TARGET.md), used in the [direct-switch comparison](FAILURE.md). The longer LongControlStableA trajectory is a separate run. The two failure-cost arms use FailControlStableA and WarmControlStableA.

The table counts clean assemblies in 20,480 matched stochastic trials, 4,096 per task. The main endpoint is 375 actions (15 seconds) with an action limit factor of 0.9. The 350-action cutoff reuses the same capped trials. Arm SD is the mean of the seven learned joint standard deviations. Grip SD is the learned gripper standard deviation.

| Reference | Net successes | Change (pp) | Change by 350 (pp) | Change in duration on common successes |
|---|---:|---:|---:|---:|
| Start | -736 | −3.594 [−3.935, −3.267] | −3.926 [−4.280, −3.587] | +39.051 actions |
| Original reward | -718 | −3.506 [−3.851, −3.174] | −3.828 [−4.183, −3.486] | +41.202 actions |
| Direct switch | 2,987 | +14.585 [+13.980, +15.180] | +15.674 [+15.058, +16.292] | −33.007 actions |

Each difference is warm-up minus the named reference, with a pointwise 95% interval from 5,000 paired resamples of initial slots within each task. The duration comparison uses only trials completed by both policies. Each arm has one training trajectory. These intervals omit variation across training runs.

| Task | Start | Original reward | Direct switch | Warm-up | Warm minus direct (pp) |
|---|---:|---:|---:|---:|---:|
| Large gear | 98.78% | 98.14% | 94.38% | 97.31% | +2.930 [+2.107, +3.755] |
| 16 mm peg | 99.05% | 99.07% | 87.96% | 98.63% | +10.669 [+9.497, +11.856] |
| 12 mm peg | 99.39% | 99.49% | 80.00% | 97.75% | +17.749 [+16.315, +19.212] |
| 8 mm rod | 99.39% | 99.37% | 93.16% | 99.22% | +6.055 [+5.106, +7.077] |
| RJ45 | 96.78% | 96.88% | 46.97% | 82.50% | +35.522 [+33.546, +37.509] |

The warm-start policy completed 2,987 more trials than the direct switch, with 2,441 fewer pure timeouts and 546 fewer safety failures. All five tasks improved in this comparison. Against original-reward continuation, RJ45 accounted for 589 of the 718 missing completions. Its 4,096 trials contained 465 safety failures and 252 pure timeouts with warm-up, compared with 106 and 22 under the original reward.

## Ordinary PPO after release

| Run | Completed | Safety | Timeout | Safety / 10k | Timeout / 10k | Mean end-of-update LR |
|---|---:|---:|---:|---:|---:|---:|
| Direct switch | 2,639,730 | 81,993 | 105,619 | 3.128 | 4.029 | 6.584e-5 |
| Value warm-up | 3,031,285 | 73,035 | 34,345 | 2.786 | 1.310 | 5.793e-5 |

The counts include all completed episodes including safety failures simultaneous with assembly. The two new-objective runs use the same starts and material catalogs, seeds and optimizer state for the actor. The counts for the first 32 actions per lane differ on the first rollout and are preserved in the comparison file. Subsequent reset times depend on the evolving policy.

| First 32 ticks | Seed | Actions | Completed | Clean | Safety | Timeout | Both flags | Cost of one | Faults |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct switch | 66 | 131,072 | 1,360 | 1,337 | 23 | 0 | 0 | 23 | 0 |
| Direct switch | 67 | 131,072 | 1,456 | 1,433 | 23 | 0 | 0 | 23 | 0 |
| Value warm-up | 66 | 131,072 | 1,371 | 1,339 | 32 | 0 | 1 | 32 | 0 |
| Value warm-up | 67 | 131,072 | 1,452 | 1,430 | 22 | 0 | 0 | 22 | 0 |

Both flags means assembly and a safety failure on the same action, included once in Safety. Cost of one counts terminals with reward −1. The initial counts describe behavior before the first policy update. Matching aggregate counts alone cannot establish identical actions.

| PPO updates | Original arm SD | Direct arm SD | Warm arm SD | Original grip SD | Direct grip SD | Warm grip SD |
|---|---:|---:|---:|---:|---:|---:|
| 200 | 0.532 | 0.633 | 0.625 | 1.566 | 1.710 | 1.724 |
| 400 | 0.539 | 0.766 | 0.721 | 1.557 | 1.886 | 1.888 |
| 600 | 0.543 | 0.890 | 0.793 | 1.554 | 2.122 | 2.070 |
| 800 | 0.547 | 1.003 | 0.840 | 1.530 | 2.394 | 2.275 |
| 1,000 | 0.547 | 1.119 | 0.882 | 1.522 | 2.704 | 2.478 |

With warm-up, average joint noise increased from 0.516 to 0.882. In the first 200 updates it stayed close to the direct switch and the gap widened later. Even with warm-up, trials that both the original-reward and warm-start policies solved took 41.2 more actions on average under the new objective. The [entropy comparison](ENTROPY.md) retains the same critic and isolates the coefficient on exploration.

### Changes within the warm-start run

Each row covers the preceding 100 updates (26,214,400 simulator actions). Arm SD is the end-of-window mean across seven arm joints. Above cap measures the fraction of actions with at least one arm command exceeding its test limit, evaluated before any clipping. The training commands are uncapped. Counts include all safety failures and pure timeouts.

| Through update | Arm SD | Above cap | Value loss | Explained variance | Safety | Timeout | Direct timeout | Direct printed loss | Warm printed loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.5764 | 6.78% | 0.001021 | 0.9009 | 5,727 | 1,756 | 1,524 | 0.000918 | 0.001004 |
| 200 | 0.6254 | 4.32% | 0.000997 | 0.9246 | 5,049 | 2,395 | 2,458 | 0.001026 | 0.000980 |
| 300 | 0.6726 | 3.47% | 0.001207 | 0.9331 | 5,809 | 3,177 | 4,212 | 0.001368 | 0.001206 |
| 400 | 0.7208 | 2.90% | 0.001299 | 0.9297 | 6,599 | 3,018 | 7,098 | 0.001907 | 0.001285 |
| 500 | 0.7580 | 2.72% | 0.001452 | 0.9292 | 7,449 | 3,349 | 9,107 | 0.002104 | 0.001421 |
| 600 | 0.7928 | 2.40% | 0.001546 | 0.9359 | 8,028 | 3,777 | 11,570 | 0.002420 | 0.001556 |
| 700 | 0.8219 | 2.35% | 0.001596 | 0.9388 | 8,374 | 3,907 | 13,958 | 0.002606 | 0.001574 |
| 800 | 0.8404 | 2.22% | 0.001597 | 0.9416 | 8,248 | 4,093 | 16,786 | 0.002752 | 0.001579 |
| 900 | 0.8623 | 2.08% | 0.001686 | 0.9427 | 8,859 | 4,360 | 18,088 | 0.002805 | 0.001695 |
| 1,000 | 0.8820 | 1.82% | 0.001691 | 0.9465 | 8,893 | 4,513 | 20,818 | 0.002832 | 0.001679 |

The [monitor](warm_monitor.py) reads the stored value estimates and their PPO return targets just before updating. Explained variance is one minus the variance of the prediction errors divided by target variance, pooling the two workers before centering. These targets include estimates beyond the rollout, so this is not a test against recorded final outcomes. Value loss averages the PPO losses across both workers. The last two columns compare the same rounded console statistic from worker zero, the only series available for the direct switch. The direct run lacks per-window exceedance and explained variance records. Smoke tests contribute no rows.

### Value estimates after 1,000 updates

| Actions completed | Direct n | Observed | Predicted | Warm n | Observed | Predicted |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 20,480 | 20.94% | 18.31% | 20,480 | 5.27% | 5.28% |
| 32 | 15,873 | 25.77% | 21.84% | 16,079 | 5.99% | 5.65% |
| 64 | 14,469 | 27.71% | 22.79% | 14,688 | 6.17% | 5.45% |
| 128 | 11,122 | 34.36% | 25.04% | 6,524 | 10.73% | 8.97% |
| 256 | 4,948 | 68.29% | 35.00% | 1,077 | 46.98% | 44.03% |
| 320 | 3,622 | 89.01% | 38.51% | 577 | 79.90% | 78.04% |

These scores use the capped validation actions. The observed outcome is failure to complete cleanly within 350 actions. At each age each policy contributes only the episodes it still has in progress. The cohorts and the action distribution differ from the frozen uncapped check below.

The warm-start critic predicted a mean failure probability of 5.28% at reset against an observed 5.27% through action 350. The direct switch underestimated failure by 50.50 percentage points at action 320, while the warm-start difference was under two points. Accurate group means can coexist with a slower and less successful policy. This comparison combines supervised fitting, access to elapsed time and an age-dependent calibration curve. It cannot isolate how much each contributed.

## Independent check after calibration

The time-aware value model with a fixed correction passed all nine checks on 81,920 fresh episodes from catalog 968. We fitted the correction on catalog 966, after the first independent check on 967 failed. Only the fresh check authorized updating the policy. The curve remained fixed throughout the policy updates. The [initial attempt](#first-attempt-before-calibration) and all checks are preserved below.

| Actions completed | Rows | Failures | Observed | Predicted | Bias (pp) | MSE | Brier | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All steps | 5,129,461 | 139,798 | 2.73% | 2.48% | −0.250 | 0.01868 | 0.01860 | 0.833 |
| 0 | 81,920 | 1,322 | 1.61% | 1.64% | +0.023 | 0.01629 | 0.01621 | 0.669 |
| 32 | 60,068 | 825 | 1.37% | 1.29% | −0.088 | 0.01343 | 0.01337 | 0.686 |
| 64 | 36,937 | 558 | 1.51% | 1.21% | −0.297 | 0.01372 | 0.01367 | 0.767 |
| 128 | 6,315 | 320 | 5.07% | 3.90% | −1.164 | 0.03558 | 0.03555 | 0.873 |
| 256 | 557 | 249 | 44.70% | 43.36% | −1.342 | 0.11250 | 0.11113 | 0.935 |
| 320 | 287 | 245 | 85.37% | 85.84% | +0.472 | 0.07769 | 0.07170 | 0.938 |

The constant based on training transitions predicts 3.10% failure. On all independent steps the raw mean squared errors are 0.027254 for predicting zero, 0.026525 for the training constant and 0.018684 for the selected critic. Its clipped Brier score is 0.018604.

These measurements use a new catalog and stochastic action stream. Every episode contributes one row at a specified age if it reached the next action. The overall row gives each transition equal weight. Raw predicted failure equals the negative of the adjusted value. Clipping to [0, 1] applies only to the Brier and reliability diagnostics.

<details>
<summary>Uncertainty and values outside the probability range</summary>

| Actions completed | Distinct slots | SE of bias (pp) | Raw below 0 | Raw above 1 | Binned error (pp) | Constant MSE |
|---|---:|---:|---:|---:|---:|---:|
| All steps | 8,191 | 0.101 | 1,286,725 | 19,786 | 0.483 | 0.02653 |
| 0 | 8,191 | 0.069 | 21,557 | 0 | 0.916 | 0.01610 |
| 32 | 6,288 | 0.060 | 16,123 | 0 | 0.711 | 0.01385 |
| 64 | 5,032 | 0.076 | 11,742 | 0 | 0.462 | 0.01513 |
| 128 | 2,301 | 0.319 | 842 | 0 | 1.253 | 0.04849 |
| 256 | 388 | 1.994 | 0 | 112 | 7.781 | 0.42025 |
| 320 | 198 | 1.789 | 0 | 177 | 6.457 | 0.80163 |

The bias standard error clusters all appearances of one initial slot. It excludes uncertainty from fitting the value function and calibration curve.

</details>

### Total simulator cost of the frozen replay

| Use | Catalog | Episodes | Actions retained | Actions simulated | Safety | Timeout | At 320 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fit | 66 | 81,920 | 5,191,180 | 6,402,048 | 1,097 | 335 | 408 |
| Fit | 67 | 81,920 | 5,086,630 | 6,291,456 | 1,147 | 256 | 318 |
| Development | 966 | 40,960 | 2,580,292 | 3,792,896 | 551 | 110 | 134 |
| First check | 967 | 81,920 | 5,183,107 | 6,402,048 | 1,211 | 289 | 347 |
| Fresh check | 968 | 81,920 | 5,129,461 | 6,348,800 | 1,077 | 245 | 287 |

The five recordings took 29,237,248 simulator actions, including the extra actions for completing late starts. They retained 23,170,670 transitions. The initial fit used 10,277,810 per full pass. Fitting the calibration curve reused only the development sample. No recording included a policy update. The separate 4,096-episode collection test and interrupted recording are excluded.

### Reproducing the follow-up

Use the [first-stage protocol](#protocol-before-the-main-replay) and the [calibration fit](#calibration-record-on-the-original-development-sample) below. Set NIST_WARM_CALIBRATION to the calibration file digest. Run warm_collect.py with 968 and live. Then use warm_adjust.py with the official data directory, check and that digest. The [fresh report](warmFresh53.json) records the held-out results and links the input fingerprints.

For the ordinary continuation, use the [failure-cost settings](FAILURE.md) and set NIST_WARM_CHECK to the digest of the fresh report. Use fresh target directories and the original 66 and 67 catalogs. [The release code](warm_policy.py) verifies the critic and restores the actor. The frozen correction is saved separately from the trainable critic parameters. The [training audit](failure_report.py) checks that it remains unchanged after both the 36-update smoke test and the independent 1,000-update run. Evaluate with NIST_VALUE_AUDIT=1 and run warm_compare.py with the official data directory to regenerate the [paired comparisons](warmComparison.json).

## First attempt before calibration

**The frozen-policy critic passed on development data but missed the independent late-age requirement. The policy stayed frozen.**

After 256 actions, 301 of 635 remaining episodes ended in failure. The model predicted 35.59% on average against an observed 47.40%. The shortfall of 11.82 percentage points exceeded the 10-point threshold. At 320 actions the gap was 8.62 points. The late-age ranking AUCs of 0.913 and 0.958 coexisted with biased mean values. These observations concern the uncapped actor at 53,000. They provide no measurement of a policy trained with this critic.

## Value regression and release decision

Each input variant uses the same starting features and the same permutation of training actions. The development sample determines the stopping point and the choice. The bias columns report mean predicted failure minus realized frequency in percentage points.

| Inputs | Passes run | Best pass | MSE | Overall bias (pp) | Reset (pp) | 256 (pp) | 320 (pp) | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original inputs | 3.0 | 0.5 | 0.019513 | −0.083 | +0.248 | −23.998 | −53.257 | No |
| Critic with time | 3.0 | 0.5 | 0.017000 | −0.133 | +0.076 | −9.181 | −9.679 | Yes |

The minimum development error occurred after the first half-pass for both candidates. Further optimization reduced training error while the best development error stayed unchanged across the four scheduled checks after pass one. The original inputs missed both late-age bias limits. The clock model passed all development criteria and was the only model evaluated on catalog 967. Its only failed check was bias at age 256.

<details>
<summary>Development error at each half-pass</summary>

| Pass | Original inputs MSE | With time MSE |
|---|---:|---:|
| 0.5 | 0.019513 | 0.017000 |
| 1.0 | 0.020119 | 0.017185 |
| 1.5 | 0.020707 | 0.017556 |
| 2.0 | 0.020742 | 0.017656 |
| 2.5 | 0.020751 | 0.017583 |
| 3.0 | 0.021086 | 0.018118 |

</details>

### Independent check on catalog 967

| Actions completed | Rows | Failures | Observed | Predicted | Bias (pp) | MSE | Brier | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All steps | 5,183,107 | 156,092 | 3.01% | 2.50% | −0.513 | 0.02035 | 0.02029 | 0.838 |
| 0 | 81,920 | 1,500 | 1.83% | 1.62% | −0.212 | 0.01847 | 0.01836 | 0.633 |
| 32 | 60,129 | 863 | 1.44% | 1.38% | −0.059 | 0.01392 | 0.01387 | 0.708 |
| 64 | 37,361 | 598 | 1.60% | 1.51% | −0.093 | 0.01450 | 0.01447 | 0.780 |
| 128 | 6,594 | 366 | 5.55% | 3.78% | −1.769 | 0.03802 | 0.03796 | 0.860 |
| 256 | 635 | 301 | 47.40% | 35.59% | −11.816 | 0.14358 | 0.14349 | 0.913 |
| 320 | 347 | 291 | 83.86% | 75.24% | −8.619 | 0.07722 | 0.07707 | 0.958 |

The constant based on training transitions predicts 3.10% failure. On all independent steps the raw mean squared errors are 0.030116 for predicting zero, 0.029209 for the training constant and 0.020348 for the selected critic. Its clipped Brier score is 0.020291.

Each episode contributes one observation at a specified age if it reached that action. The all-steps row gives every transition equal weight. Predicted failure is the negative of the raw value estimate. Only the Brier scores and reliability bins clip estimates to [0, 1].

<details>
<summary>Uncertainty, out-of-range predictions and reliability</summary>

| Actions completed | Distinct slots | SE of bias (pp) | Raw below 0 | Raw above 1 | Binned error (pp) | Constant MSE |
|---|---:|---:|---:|---:|---:|---:|
| All steps | 8,192 | 0.111 | 1,228,302 | 7,495 | 0.439 | 0.02921 |
| 0 | 8,192 | 0.081 | 21,759 | 0 | 1.139 | 0.01814 |
| 32 | 6,287 | 0.065 | 14,462 | 0 | 0.636 | 0.01442 |
| 64 | 5,083 | 0.080 | 8,230 | 0 | 0.484 | 0.01598 |
| 128 | 2,324 | 0.319 | 1,567 | 2 | 1.786 | 0.05302 |
| 256 | 407 | 1.760 | 67 | 19 | 13.020 | 0.44555 |
| 320 | 221 | 1.846 | 5 | 90 | 9.396 | 0.78752 |

The descriptive standard error (SE) groups repeated uses of each initial slot, including all its retained steps. It omits uncertainty from fitting and model selection. Binned error averages the absolute gaps between mean predicted and observed failure within bins, weighted by bin size. The constant uses the failure fraction among all training transitions at every age. These diagnostics leave the release thresholds unchanged.

</details>

### Replay cost

| Use | Catalog | Episodes | Actions retained | Actions simulated | Safety | Timeout | At 320 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fit | 66 | 81,920 | 5,191,180 | 6,402,048 | 1,097 | 335 | 408 |
| Fit | 67 | 81,920 | 5,086,630 | 6,291,456 | 1,147 | 256 | 318 |
| Development | 966 | 40,960 | 2,580,292 | 3,792,896 | 551 | 110 | 134 |
| Independent check | 967 | 81,920 | 5,183,107 | 6,402,048 | 1,211 | 289 | 347 |

Across these recordings the fixed actor took 22,888,448 simulator actions. 18,041,209 actions belong to the requested start prefixes, of which 10,277,810 enter each complete fitting pass. Later starts run only to finish earlier episodes. Checks and smoke runs are excluded from the fitted sample.

The recorded streams use separate random seeds and disjoint initial catalogs for training, selection and checking. They use the stored per-lane material parameters. A 4,096-episode engineering check and a recording interrupted by thermal protection are excluded. The interrupted job produced no replay file. The official policy evaluation bank is disjoint from all four catalogs.

## Reproduction

Use the pinned Isaac Lab checkout and run from NIST-official. Set MODEL to the verified 53,000 checkpoint and run warm_collect.py with a catalog number (66, 67, 966, 967) and live. The collection uses no policy updates. The files remain under target20/valueReplay. Exact inputs and outcome conventions are recorded by [warm_replay.py](warm_replay.py) and [warm_data.py](warm_data.py).

Run warm_fit.py with the official data directory, fit and 20 on CPU. Then run it with the same directory, check and the SHA-256 of the development report. [warm_score.py](warm_score.py) implements the stopping and release criteria. [The development record](warmDevelopment53.json) includes both score traces and input digests. The [independent check](warmCheck53.json) stores the one selected model and its diagnostics.

This protocol isolates a warm start for the value function from a simultaneous
policy update. The original failure-cost continuations are in [FAILURE.md](FAILURE.md).
The separate long comparison in [LONG.md](LONG.md) continues with the original reward.

## Protocol before the main replay

* Start from the verified 53,000 checkpoint (SHA-256
  `95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd`).
  Freeze the entire actor, including the action standard deviations and its
  observation normalizer. Run the stochastic policy without the evaluation cap,
  using the same 350-action horizon, five tasks with equal probability, and uniform
  draws within task as the ordinary failure-cost continuation.
* Use independent draws from four rank catalogs with the stored lane materials.
  Check every pair of catalogs and the separate validation bank for exact
  task/state intersections. Use 81,920 starts each from catalogs 66 and 67 for
  fitting, 40,960 from 966 for development, and 81,920 from 967 for the final
  check. A 4,096-start engineering check uses a different random stream and
  contributes no samples to the fit or the measurements. Repeated starts from
  one slot are allowed. Each recording retains a fixed prefix of **issued**
  starts through their ends, so slow episodes cannot be lost at the cutoff.
* Save only pre-action critic inputs, after the 53,000 critic's fixed state
  normalizer and perception encoder (150 + 128 float32 features). Verify that
  the two original networks remain unchanged throughout recording. Check actual
  rewards, terminal flags and the whole age, slot and lane history. Reject a run
  on any solver fault. The target is the full undiscounted Monte Carlo return
  of the fixed policy, 0 on clean success and −1 on safety failure or pure
  timeout. Safety takes precedence over simultaneous assembly. All steps in a
  trajectory get the same return. No bootstrap, censoring, branch, class
  balancing, or action selection enters this regression.
* Initialize the residual value network from 53,000 with a zero scalar output
  layer. Fit all its residual and output layers with Adam (learning rate 0.0001,
  batch size 4,096, maximum gradient norm 1, shuffle seed 448104 + pass index).
  Split each pass into two halves, keeping the smaller final batch of each half.
  Compare the original inputs
  with a critic-only variant adding a fixed basis of elapsed steps before the
  action. At age t the added features are 4 max(t − k, 0) / (350 − k) for
  k in {0, 128, 224, 256, 288, 320, 336, 344}. The added input weights start
  at zero. Keep every policy input unchanged. Use the same start, minibatch order,
  and loss on the same recordings. A clock changes the information available
  to the critic, so a clock run cannot isolate warm-up alone.
* Monitor raw mean squared error per transition on 966 after each half pass,
  without clipping the prediction. Treat a decrease of less than 0.5% in the
  running minimum over four checks after the first complete pass as a plateau.
  Retain the best development checkpoint. If still improving at the planned
  limit of 10 passes, report the trace and continue the fit before releasing any policy.
* Check mean predicted failure (−V) against realized failure on all steps and
  separately at 0, 32, 64, 128, 256 and 320 completed actions. Each age includes
  only episodes that reached the next action. Report the raw error, outside-range
  counts, reliability bins, clipped Brier score and rank AUC. The practical gate
  requires lower raw all-step error than either zero or the constant training
  failure fraction per step, absolute mean bias at most 1 percentage point on
  all steps and at reset, and at most 10 points at both 256 and 320 with at least
  100 observations at each late age. Also require lower late-age raw error than
  the all-step training constant at each of those two ages. These are operational
  thresholds for this test, not a claim of exact convergence or reliable values
  at every individual state.
* Prefer the original architecture if it passes on 966. Otherwise consider the
  clock variant if it passes. Apply the same gate to the preselected candidate
  once on 967 before releasing the actor. The 8741 validation outcomes play no
  role in fitting, stopping, or selection. If released, first test only ordinary
  PPO from the original 53,000 actor and its optimizer with the selected critic
  and fresh critic optimizer state. Keep the original failure-cost settings,
  including entropy coefficient 0.006, discount 1 and GAE parameter 0.9. Report
  any change to that plan explicitly and keep replay cost separate from PPO steps.

## Follow-up after the failed 967 check

This follow-up was specified after observing the first check and before collecting
catalog 968. It keeps the selected clock model fixed and estimates an additive
correction to predicted failure using only the original development set (966).
The earlier failure on 967 remains part of the record. Its observations never
enter the fit.

Use a continuous piecewise linear function of completed actions with knots at
0, 64, 128, 192, 224, 256, 288, 320 and 349. Fit the observed failure indicator
minus predicted failure with equal weight per observed transition. Penalize
the sum of squared knot heights with coefficient 64 and the sum of squared
neighboring differences with coefficient 128, relative to the **sum** of
squared residuals. Solve the linear system directly. This keeps the ordering at
each age and introduces no action or policy inputs. No value clipping enters
the fit, release decision or PPO.

Report five-fold out-of-fold diagnostics on 966. Assign initial slots within task
by a seeded shuffle (442968) and keep every episode and transition from the
same slot together. Each diagnostic fold uses only the remaining slots to fit
the correction. This assesses transfer of the adjustment within development,
which previously determined the base critic and stopping point. Freeze one
correction fit to all of 966 before collecting a fresh 81,920 starts from
catalog 968 with seed 720968. Apply the unchanged gate once. If it passes,
store the adjustment as a fixed critic buffer for the full continuation,
subtracting it from the predicted value at collection, bootstrap, optimization
and evaluation. Retain the actor, optimizer and ordinary PPO comparison plan.
Keep the extra replay and calibration costs separate.

### Calibration record on the original development sample

Run [warm_adjust.py](warm_adjust.py) with the official data directory and `fit`
to reproduce the [calibration record](warmCalibration53.json). The five folds
contain 8,164, 8,158, 8,192, 8,207 and 8,239 starts. Within each task in
order 0 through 4, start with increasing slot IDs including unused slots.
Use one CPU PyTorch generator seeded 442968 and assign the shuffled positions
modulo five, starting at zero. Use only the other four folds when estimating
a correction for each held-out prediction.

| Completed actions | Before, bias (pp) | Out of fold, bias (pp) | Before, MSE | Out of fold, MSE |
|---|---:|---:|---:|---:|
| All steps | −0.133 | −0.001 | 0.01699969 | 0.01688820 |
| 0 | +0.076 | +0.116 | 0.0165013 | 0.0165042 |
| 256 | −9.181 | −0.091 | 0.095971 | 0.087744 |
| 320 | −9.679 | −0.870 | 0.092303 | 0.083732 |

The adjustment reduced late bias and slightly increased error at reset.
For replication, the final fit on all of 966 adds 9.145 and 8.930 percentage
points to predicted failure at ages 256 and 320. It subtracts those same
amounts on the 0 to −1 value scale. The out-of-fold predictions involve
five different corrections. The single final curve preserves within-age
ordering when applied to a new table. The release decision uses the fresh
table and excludes these development scores.

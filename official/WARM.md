# Value warm-up before switching to failure costs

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

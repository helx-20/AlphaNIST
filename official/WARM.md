# Frozen-policy warm-up after changing the terminal reward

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

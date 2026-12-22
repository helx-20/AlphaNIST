# Longer training without the entropy bonus

## Protocol

We kept the original NIST reward. The [short study](SEARCH.md) compares
ordinary PPO with two ways of using safety splits. After observing the
ordinary and plain split results, but before scoring the third arm or any
additional checkpoint, we specified this longer comparison. It follows
the independent short replication, regardless of its result. The original
short selection and confirmation rules stand.

**Primary comparison for this extension.** Measure the change in five-task
mean clean success at 59,000 between the selected method and ordinary PPO.
Use the ordinary and selected 54,000 policies from the screening run on
workers 66/67, as recorded by the selection lock. Keep all parameters of
each policy, value network, running observation statistics, optimizer
moments and its own learning rate. Resume at 54,001. Continue each arm for
5,000 updates of 8,192 lanes times 32 actions. The added cost per arm is
1,310,720,000 actions and the total since 53,000 is 1,572,864,000.

* Retain entropy coefficient zero in both arms, trainable Gaussian scales,
  uncapped training, the official reward, discount 0.995, GAE parameter
  0.9, adaptive KL target 0.01, five epochs and four minibatches.
* Start fresh episodes on both arms with shared worker seeds 68/69 on
  the original 66/67 catalogs and materials. Check identical first
  assignments and initial observations. All running paths and random
  streams restart after 54,000, so this is a two-stage continuation.
  A separate 36-update engineering check on workers 974/975 with the same
  catalogs is excluded and cannot initialize either production run.
* Both policies use equal task probabilities and uniform starts within
  task. In the selected arm keep the frozen safety classifier, branch
  schedule, weight corrections and choice of return estimator locked in
  the first screen. The classifier continues to describe the 53,000
  policy. No policy actions are screened.
* Reuse the original 54,000 evaluations and score 55,000 to 59,000 at
  each thousand updates. Use validation8741, 20,480 matched trials at
  every point, with 4,096 trials per task, stochastic actions, factor 0.9
  and 375 actions. A safety event overrides assembly. Check that solver
  faults are absent. Report paired 95% intervals from 5,000 draws of
  observed initial slots within task, earlier endpoints, task results
  and differences to 53,000. Do not substitute a higher intermediate
  result for 59,000.
* Show all five new endpoints even if the two arms change order. Also
  compare the gap at 59,000 with the gap at 54,000 using the same slot
  draws. The initial comparison informed selection, so this change
  is descriptive. This extension reuses the screening data, has one
  training run per arm and cannot independently confirm a gain.

The [original longer runs with the entropy bonus](LONG.md) used a
different continuation schedule. The separate [failure-cost reward
study](WARM.md) ended with its completed results. We withdrew the further
[entropy change for that reward](ENTROPY.md) before it ran.

# Does the frozen risk score still find unsafe continuations?

## Plan recorded before replay

This analysis measures the ability of the **same** fixed classifier to identify unsafe continuations at different checkpoints. It has no role in selecting policies on the confirmation banks. The training comparison uses final equal-task success at equal simulator steps.

Freeze the 53,000 start, the original reward, zero entropy coefficient, mean-return screen at 54,000 and its continuation at 59,000. Bind hashes to the selection record and training logs. Run each actor stochastically, uncapped, with 350 actions available at reset. Reuse the separate diagnostic catalog and lane materials from `forkMain`. Sample each of five tasks with probability 0.2 and draw uniformly within task. Keep the same action and reset RNG seeds across policies. Since the trajectories diverge, treat the checks as paired within each policy only.

After 352 steps of warmup, inspect positive-age states at 96 instants eight actions apart. Compute the safety output from the three-class critic trained on equal numbers of steps per episode (`StableEqual20`, 426e2dbb). Retain the scores before actions, the original reset ID and catalog slot. Record the safety score every action as well, to measure capacity for more frequent checks. Never compare actions.

1. Within each task and time, take 20 tickets from each of four pools. Uniform tickets cover all eligible states. The previous broad rule uses the top 10%, 3% and 1% at total fan 2, 4 and 8. The current limited rule uses the top 1% and 0.25% at 2 and 4. Use the latter with both the all-step and equal-episode safety models. Each source contributes fan minus one extra tickets. Use a fresh random permutation of the pool before each reuse. Omit cells empty for any arm from all four. Report the number of distinct source frames.
2. Separately, use every extra ticket from the limited equal-episode rule. Match this total within each task across the 96 instants, once by rounding a multiple of the square root of the score (cap 4), once by rounding a multiple of the score (cap 8). Ties at a boundary favor earlier instants then lower lanes. These are retrospective allocation references with access to future **scores**. They do not use outcomes, have no instantaneous capacity limit and are separate from the live training algorithm.

Run two new stochastic continuations per issued ticket. Restore age, physical state, material, slot, observations, action history and warm state. Check live lane isolation, immediate state error, divergent actions, the time limit and solver faults. Report safety terminations per continuation and per 10,000 continuation steps, including the subset within five actions of insertion. Compare rules within policy with paired resampling of disjoint 8-inspection time blocks and, separately, catalog slots. Aggregate weight 1/fan over unsafe extra continuations by reset ID before computing concentration. This quantity excludes the original continuation and does not estimate PPO sample size.

Report observed training counts separately, in 1,000-update windows. The low-weight buckets contain the source after a split as well as its copies. A high failure yield alone says nothing about final policy success.

## Coverage on natural trajectories

The [coverage diagnostic](drift_hits.py) uses the original unbranched actions.
No replay outcomes are used. Include starts at ticks 352 through 1,112,
zero based, so every start has the full 350 actions available. Inspect all
eligible lanes through tick 1,461 **before** filtering by start. A check
immediately before a terminal action is one action from termination.
Count a start at most once per horizon and include first-action failures,
which cannot be selected after a positive age.

Compare the limited rank rule every eight actions with the score rule
every action, both before and after the latter's same-task room limit of
half the new resets. The score rule uses the fixed [training scales](SCORE.md).
All paths have unit weight and multiplier one throughout. A selection here
does not produce a copy, consume a future slot or reduce a future path's
remaining capacity. The rates describe opportunities under the natural
stream. Actual training and independent continuation outcomes are reported
separately.

## Checking the recorded scores

The original CPU reproduction did **not** meet its 0.0002 tolerance at 53,000.
The two largest absolute discrepancies were 0.000954 and 0.000916. Of 47,232
tickets, 618 and 3,129 respectively reached the tolerance. These counts
include repeated tickets. The saved outcomes and selected rows are unchanged.

The Isaac Lab entrypoint enables TF32 for CUDA matrix multiplications.
Before inspecting the independent continuation results, we added a
[same-device check](drift_precision.py). Reload the saved features into their
original lane numbers, keeping the batch size at 2,560. The classifier is
row-local, so unselected rows may be zero. Run each classifier on the same
GPU with the original backend settings and require a maximum discrepancy
below 0.000001. Disable TF32 on that GPU, repeat the forward pass, and require
agreement with the independent CPU FP32 pass within 0.0002. Keep the original
CPU versus simulator errors, counts and pass flag in each report, alongside
the matched comparisons. Neither scoring check changes any ticket or label.

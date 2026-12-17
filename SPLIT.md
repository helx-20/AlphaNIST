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

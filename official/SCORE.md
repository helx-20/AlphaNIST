# Per-action safety branching

## Fixed design before training

**The sole performance criterion is five-task mean clean success at the final checkpoint.** Compare with ordinary PPO after exactly 1,000 updates of two workers, 4,096 lanes each and 32 actions per update (262,144,000 new simulator actions per arm). Use the same 53,000 start, optimizer, original reward, entropy coefficient zero, learnable action scales, uncapped simulation and PPO hyperparameters as the [short study](SEARCH.md). Count repeated failures in training. Record failure counts, multiplicity and weights to describe sampling. None is a screening or stopping threshold.

### Source selection and capacity

On each step, before sampling any action, use the frozen equal-episode safety classifier (426e2dbb) to score the current states. Only states with positive age may split. For task-specific scale c₀ and score c, request the nearest integer to c/c₀ with half ties rounded up, clipped to 1 through 8. One means keep the original alone. The j-th additional copy has priority c/(j+0.5) for j=1,…,7. Give priority to larger values that reach c₀, breaking exact ties by lower lane and then lower ordinal.

For each source, maintain an integer path multiplier D, initially 1. Limit total fan k at that action to floor(32/D) and set D ← Dk on each child including the original. A path can split again on the next step. Each split preserves the sum of 1/D over the leaves. Every leaf carries at least 1/32 of the starting mass, so a reset has at most 32 final leaves, counting already terminated siblings.

A task with n newly reset lanes can supply at most floor(n/2) copies. Take the highest eligible priorities in that task up to capacity. Select m destination lanes uniformly without replacement from its n resets, independently of their scores. The other n−m new episodes receive initial weight n/(n−m), including weight 1 if m=0. This restores the task's reset mass and corrects the random thinning of each slot. A child inherits its parent's weight divided by k. The absolute transition weights therefore lie in [1/32, 2]. This correction concerns sampling and does not imply unbiased clipped PPO updates.

Keep the preceding terminal rewards and done flags for all newly reset lanes. Exclude overwritten starts from actual start counts. Use all actions in weighted PPO and the mean continuation of the immediate children for the common prefix within a rollout, as in [the return estimator](SEARCH.md). Across rollout boundaries use the ordinary value bootstrap. Never rank, score or choose candidate actions.

### Calibration

The [historical diagnostic](scoreCapacity53.json) uses 960 actions after warmup from the frozen 53,000 stream. Only current task, age and score enter calibration. For each task, pool priorities across those actions and set a provisional scale to the first millionth strictly above the first priority outside the summed half-reset budget. The provisional scales in task order are 0.119050, 0.075094, 0.067397, 0.092623 and 0.133414. The historical stream had 39,501 resets and 18,556 spaces in 960 actions of 2,560 lanes. Of 18,556 requested copies, 12,038 fit at the time and task in which they were requested. Two of 8,297 split events reached fan eight. This calculation has no feedback from actual copying or repeat splits.

### Pre-training revision

The provisional thresholds left 35.1% of available positions unused because copies cannot transfer across tasks or time. Before any engineering or training run, we [compared eight scale factors](scoreSweep53.json) on that same historical stream. The highest tested factor filling at least 95% of available positions was 0.5. The **fixed training scales c₀** in task order are **0.059525, 0.037547, 0.0336985, 0.0463115 and 0.066707**. Use them unchanged in the screen and both replications. No outcome labels or policy evaluations entered this choice.

At those scales the historical requests totaled 67,691 and 17,740 fit (95.60% of capacity). The numbers of events receiving two through eight total children were 8,196, 2,510, 855, 327, 98, 21 and 5. The preceding provisional calculation remains for comparison. These counts describe single decisions on an unchanged stream, before repeat splits.

### Screening and independent replication

Exclude the 36-update engineering check on workers 966/967. Screen on workers 66/67 against the exact matched zero-entropy control 89e70245 on validation8741 (20,480 paired trials). Evaluate once at 54,000. If and only if the net success difference is positive, lock and retrain each arm on two independent worker pairs 78/79 and 80/81. Score the start and four final policies on four fresh disjoint tables with seeds 2453000, 2453100, 2453200 and 2453300. Keep them separate from all prior training, screening and confirmation catalogs.

Use the [same confirmation rule](SEARCH.md) with 4,096 trials per task per table, stochastic actions at cap 0.9 and 375 steps. Require complete paired trials free of solver faults. A safety termination overrides simultaneous assembly. Require a positive difference for both training pairs and a strictly positive lower limit of the paired 95% interval for their average from 5,000 within-task, within-table slot resamples. The interval describes uncertainty in evaluation slots, conditional on those two training pairs. All results, including failed replications, stay in the record.

### Timing of the last split

[Match each failure](score_distance.py) to the final segment on its physical
lane, checking the start ID and slot. Measure the number of actions from
the most recent split on that path through termination, including the
terminal action. A split just before failure has distance one. Count
unbranched paths separately. A terminal can propagate directly through
the most recent fork by averaging GAE only if that fork and terminal are
in the same rollout and the fork is not on its first step. This describes
which prefixes could receive that update, not the size of a gradient.
Multiple leaves from one start count separately. Distinct starts for a
union of bins are recomputed, since siblings can have different distances.
A product above 16 cannot split further even if it is below 32.

## What does averaging the continuations change?

The [prefix calculation](score_prefix.py) holds the realized actions,
values, rewards, terminal flags and lane assignments fixed. It compares
the observed return estimator with following only the continuing source
at each fork. Both estimators still see every branch as a separate
training example after the fork. This is a diagnostic on one collection.
It cannot estimate the success of a policy retrained with different returns.

Let $A_t$ be the logged raw advantage, measured as return minus value.
On a source about to split define $d_t$ as the arithmetic mean of $A_t$
over its immediate children, including itself, minus its own $A_t$.
Set $d_t=0$ elsewhere. With $\Delta_t$ denoting the source-only advantage
minus the logged advantage, work backward within the current rollout.

$$
\Delta_{31}=0,\qquad
\Delta_t=\gamma\lambda(1-\mathrm{done}_t)(\Delta_{t+1}-d_{t+1}).
$$

The correction uses the continuing lane's own future change once.
The child mean already includes any later pooling on the logged paths.
The first action of a rollout has no predecessor inside that rollout.
The check compares the sum of absolute fork changes with the online
counter. Float32 addition and subtraction of the value can cause small
rounding errors. A [CPU rollout test](test_score_transition.py) compares
all restored values with a second pass through the installed ordinary GAE.

The prefix share counts actions with a reachable later fork in this
rollout, even if all child advantages agree. Separately standardize
each estimator on its own worker rollout, using the original unweighted
mean and sample standard deviation. Report the coefficient-weighted
root mean squared difference relative to the root mean square of the
logged estimates. Standardization can also change non-prefix actions.
These quantities precede PPO clipping.

For each distinct start, classify all final leaves as all successful,
all failed or mixed. Exclude an entire start from this breakdown if
any leaf is unfinished at the cutoff. Report these censored starts
separately and retain them in the full sample accounting. Repeated
failures from one start remain part of the training counts.

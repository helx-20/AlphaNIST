# Testing safety resampling against ordinary PPO

## Decision rules recorded before the new screens

The primary endpoint is five-task mean clean success by 375 actions under the
0.9 execution cap with stochastic actions. Each task has the same number of
trials. A safety failure overrides a simultaneous assembly. Solver-fault episodes
are invalid. The full trial counts and identical paired starts are required for
confirmation. A run with a fault cannot silently drop one member of a pair.

Compare the safety sampler with an ordinary PPO run at the same starting policy,
optimizer, reward, entropy setting, number of workers and number of training
actions. Use the 53,000 checkpoint in [the long study](LONG.md), two workers of
4,096 lanes, 32 actions per update, five epochs and four minibatches. Tasks and
initial states within task are uniform. In the split arm each source passes its
weight to its children. The retained low-risk states account for those replaced.
These corrections apply to sampling. They do not establish unbiasedness of
clipped, normalized PPO under a changing policy.

### Screening

The existing validation8741 bank and workers 66/67 are for screening. Report
every planned endpoint, including negative results. Also report distance to
the 53,000 policy. A relative win can coexist with loss of absolute performance.

* Keep the decision rule for the [long original-reward comparison](LONG.md)
  separate. Use its final matched endpoint after the scheduling decision,
  without searching for an earlier peak.
* In the first new screen set both entropy coefficients to zero. The action
  distribution stays stochastic, its standard deviation remains trainable and
  its optimizer state is restored. Keep the official training reward,
  discount 0.995, GAE parameter 0.9 and adaptive KL target 0.01. Compare
  ordinary, limited safety splitting and the same splits with averaged
  continuation estimates. All three use the same full-batch PPO weighting
  code. Ordinary gives each transition weight one.
* Each short arm has a single scoring endpoint after 1,000 updates
  (262,144,000 actions). A 36-update engineering check is excluded. The first
  short screen uses two prespecified treatments and one shared matched control.
  Within that screen nominate the treatment with the larger positive net gain
  in successes. Prefer the simpler split if tied. If neither beats ordinary,
  neither qualifies. A gain from changing entropy alone does not count as
  a sampling gain. Record further changes before their training runs.
* Prioritize a positive short screen for replication because it permits more
  independent training runs per hour. If no short treatment qualifies and the
  long study is positive, use the long study's terminal training budget and
  optimizer settings for both arms.

### Reusing the ordinary control

Every subsequent 1,000-update screen at the same settings reuses the same
ordinary endpoint. The [reference record](searchScreen.json) is pinned
by the [first selection](choice45.json). Before calculating a new
difference, [check_baseline](search_screen.py) verifies the ordinary
training record, both catalogs, the starting and ending model digests,
and the trial records. A different training run with the same success
count cannot substitute for this baseline.

| Role | Model | Worker seeds | Entropy coefficient | New actions | Clean / 20,480 | Success | Model digest | Trial digest |
|---|---:|---|---:|---:|---:|---:|---|---|
| Start | 53,000 | — | — | 0 | 20,209 | 98.677% | 95cc37b7 | 53f98424 |
| Shared screening control | 54,000 | 66/67 | 0 | 262,144,000 | 20,240 | 98.828% | 89e70245 | 0813dfd9 |
| Original entropy reference | 54,000 | 66/67 | 0.006 | 262,144,000 | 20,190 | 98.584% | 3eb2d514 | 7ba17a57 |

Digests above are eight-character prefixes. Validation uses the same
20,480 trials on validation8741 (bank digest 3dab54f3). Use the matching
entropy coefficient for the baseline. The [long extension](EXTENSION.md)
reuses the 54,000 control and adds checkpoints from a scheduled episode
restart on workers 68/69. Its checkpoints apply to the same two-stage
schedule only. Independent confirmation uses fresh training pairs and
held-out evaluation tables, kept separate from these screening results.

### Prefix estimates in the second treatment

At a fork within the current 32-action batch, use all immediate child
continuations to compute the return for the single pre-fork transition.
The continuing source counts once. Future actions are sampled separately
and are never selected by their scores. For a common starting value V and m
equal-weight children with advantages A_j, pass V plus λ times the arithmetic
mean of A_j to the preceding action. Its return is the immediate reward plus
γ times this quantity. The backward recursion handles nested forks from the
latest to the earliest. Each child keeps its own targets after the fork.
The policy and critic share the resulting return targets before the usual
advantage standardization. A low-risk prefix cut by replacement bootstraps
from its original value. There is no change across batches.

### Confirmation

1. Lock one treatment and its budget before scoring a fresh bank. Retrain
   from 53,000 independently with worker pairs 70/71 and 72/73. Each pair
   uses one common set of training catalogs and initial assignments between
   ordinary and treatment. Different pairs use independent catalogs.
2. Evaluate all four models and the start on four fresh, disjoint state tables.
   Each table uses 8,192 initial slots, eight action seeds, 2,560 lanes per
   seed, and 4,096 trials per task. This gives 81,920 trials per model.
   Audit exact task/state disjointness against the screening and training
   catalogs and verify the model, slot, task, tag and observation identities.
3. Give both training pairs the same weight. Within each bank and task,
   resample distinct observed initial slots with replacement 5,000 times.
   All repetitions of a slot travel together, using identical selections for
   both training pairs and all models. Average the 20 bank/task contrasts
   with equal weights. Report each pair and the average with percentile
   intervals. Task breakdowns are descriptive.
4. Require a positive point difference for **each** training pair and
   a **strictly positive lower endpoint** of the paired 95% interval for
   the average. This interval covers evaluation sampling only. Two training
   pairs give limited evidence about between-run variation. Repeated attempts
   increase the chance of an apparent win. Preserve all failures and retire
   any opened confirmation bank from later confirmation attempts.

### Additional descriptive comparison

The final long comparison had 23 of its 25 net gains on RJ45. After that
reading and before the first new screen was evaluated, we added a separate
display of RJ45 and the equally weighted average over the other four tasks.
The latter uses the same paired draws as the full analysis with the first
four task differences averaged in each draw. Both are descriptive. The
selection and confirmation rules above always use all five tasks.

### Prespecified follow-up

If the split trials do not replicate a gain, use [the online reset protocol](HISTORY.md).
The frozen-policy projection informed that choice. Its effective sample size
ratios are diagnostics. Only paired policy success on fresh data can validate
a gain.

## Advantage normalization diagnostic

For [per-action splits](SCORE.md) and [online reset reweighting](HISTORY.md),
the [training observer](advantage_trace.py) stores the raw advantage
(return minus value), standardized advantage and sampling weight on every
action. It reads each worker's full 32 by 4,096 rollout before the first PPO
minibatch. This record does not change normalization, rewards, minibatches,
policy actions or the final success criterion. The old control has constant
unit weights, so changing the averaging weights would leave it unchanged.

The [offline check](advantage_check.py) reconstructs the unweighted reduction
and compares it with the stored advantage. It verifies the sampling weights
and normalized failure coefficients against the PPO coverage ledger. For a
hypothetical weighted reduction, use coefficients $w_i$ normalized over each
worker rollout and rounded to float32 as in the loss. With raw advantages $x_i$
and $n=131072$, calculate

$$
m_w=\frac{\sum_i w_i x_i}{\sum_i w_i},\qquad
s_w^2=\frac{n}{n-1}\frac{\sum_i w_i(x_i-m_w)^2}{\sum_i w_i}.
$$

Compare $(x_i-m_w)/(s_w+10^{-8})$ with the same formula using unit weights.
Use double precision on both sides so a rounding difference alone cannot
create a sign flip. The same sample-size correction as ordinary PPO is used
for both reductions. This is a sensitivity check, not an unbiased variance
estimator. Pool only after reducing each worker rollout separately.

Report strict sign crossings by action count and by coefficient mass. Count
exact zeros on either side separately. Also report what share of the original
absolute advantage, multiplied by the loss coefficient, belongs to crossings.
A sign change close to zero can have little influence. These diagnostics do
not measure clipped gradients or changes in success from retraining.

From the log directory, after verifying the training report, run

    ./pyfast "$a/advantage_check.py" "$root/target20" score 66 1000

Use the same command with the corresponding method, first worker seed and
update count for each other run.

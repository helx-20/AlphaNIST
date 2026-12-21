# Learning the starting distribution from completed episodes

## Why test another reset rule?

The [earlier dual-worker experiment](STABLE.md) guided initial states with a
classifier. Its validation success was 98.17% against 98.75% for its ordinary
continuation. It also used the older training task mix. The proposed experiment
keeps the uniform evaluation target and learns the failure frequency and cost
of each starting slot from its own training outcomes. It does not split any
running trajectory or use the classifier to propose a reset.

## Frozen-policy diagnostic

Would these statistics transfer to other action draws on the same slots?
We took the two 8,192-slot tables from the [ordinary continuation](TARGET.md).
They had 2,171,148 and 2,192,736 completions over 1,000 PPO updates.
We evaluated candidate proposals using new uniform draws on those same tables,
with the original 53,000 policy held fixed. The two streams are the training
recordings of the [value warm-up](WARM.md). Across 163,840 complete episodes
and 10,277,810 actions there were 2,244 safety failures, including 1,878 after
action five, and 591 pure timeouts. These uncapped 350-action training
episodes are separate from validation.

The table reports ratios to uniform sampling. Cost is expected actions per
episode. Raw failures and effective sample sizes (ESS) use equal expected
action budgets. For the safety score the proposal component is proportional
to the square root of the estimated safety failure probability. The other
scores also divide the probability by expected duration before taking the
square root. Adjusted safety excludes contact failures in the first five
actions from its score. All columns use the same outcome definitions.

| Proposal component | Mix | Cost | Raw failures | Failure ESS | Safety ESS | Safety ESS after five | Timeout ESS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 0% | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Safety | 25% | 1.042 | 1.190 | 1.106 | 1.134 | 1.094 | 1.011 |
| Safety | 50% | 1.085 | 1.364 | 1.141 | 1.185 | 1.125 | 0.998 |
| Safety per action | 25% | 0.995 | 1.246 | 1.101 | 1.141 | 1.092 | 0.974 |
| Safety per action | 50% | 0.990 | 1.494 | 1.131 | 1.201 | 1.130 | 0.928 |
| Adjusted safety per action | 25% | 0.998 | 1.165 | 1.076 | 1.106 | 1.096 | 0.975 |
| Adjusted safety per action | 50% | 0.996 | 1.331 | 1.097 | 1.152 | 1.136 | 0.929 |
| All failures per action | 25% | 1.000 | 1.263 | 1.127 | 1.134 | 1.086 | 1.101 |
| All failures per action | 50% | 1.000 | 1.527 | 1.184 | 1.189 | 1.121 | 1.168 |

Let $r_i=q_i/p_i$ denote the change in sampling probability for start $i$,
$L_i$ its observed duration, and $F_i$ the binary outcome of interest.
For each worker and a budget $B$, let $C=B/\sum_i r_i L_i$. The projected
raw failures, sum of importance weights on failures, and sum of squared weights
are $C\sum_i r_i F_i$, $C\sum_i F_i$, and $C\sum_i F_i/r_i$. Add the two
workers' first and second moments before computing $(\sum wF)^2/\sum w^2F$.
This measures weight concentration on terminal events. Shared starts, policy
updates and correlation between transitions limit its interpretation.

At 50% mixture with all failures per action, the projected raw ratio is 1.527
(95% interval 1.349 to 1.729), and the projected failure ESS ratio is 1.184
(1.156 to 1.213). [The calculation](slot_projection.py) deletes one initial
slot at a time within worker and combines jackknife variances on the log scale.
[Full results](slotProjection53.json) hold the histories and proposals fixed.
We used this diagnostic to choose the score. The intervals omit selection and
training variation. The forecast assumes substantial history at the outset.
Learning from empty history, running PPO and measuring validation success
require a separate test.

## Planned online test

This follows the [split screens](SEARCH.md) if those do not produce a
replicated improvement. Keep the original reward, discount 0.995, GAE 0.9,
zero entropy coefficient and full weighted PPO. Start at 53,000. Compare
one 1,000-update endpoint with the same ordinary zero-entropy control on
workers 66/67 and validation8741. This is 262,144,000 actions per arm.
The 128-update engineering run on workers 966/967 exercises two probability
updates and is excluded. A positive gain in clean completions qualifies
for replication. The primary outcome remains equal-task clean success by
375 actions with factor 0.9. Count all failures at their original occurrence,
including those in the first five actions.

* Start with probability 0.2 per task, uniform within task. Each worker
  updates its own table. Group starts by the tick before their first action,
  beginning at zero. Cohorts span 1,600 ticks (50 PPO updates). A cohort that
  ends just before tick $b$ affects new starts from $b+350$ onward. The last
  start has had the full horizon. First use occurs at tick 1,950.
* At each refresh, multiply old totals by $2^{-1/6}$ and add one complete
  cohort. The half-life is 300 updates. For each slot let $f,n,c$ be its
  decayed failures, completions and actions. Use only outcomes from this run.
  Safety overrides assembly. An unsuccessful timeout counts once.
* Within task, calculate $a=(\sum f+1)/(\sum n+100)$ and
  $d=(\sum c+640)/(\sum n+10)$. Smooth each slot with 32 observations
  at the task averages. The score is $s_i=\sqrt{(f_i+32a)/(c_i+32d)}$.
  For $K$ slots in the task, $p_i=0.2/K$ and
  $q_i=0.5p_i+0.1s_i/\sum_j s_j$, summing over that task.
* Each reset uses a fresh uniform number from the worker's original stream.
  [The sampler](online_starts.py) maps it through the current cumulative
  distribution only on assignment. Each transition keeps the issuing
  $p_i/q_i$ until termination, even if the table changes. This ratio is
  positive and at most two. As in the control, the PPO loss divides by
  the worker rollout mean and uses every transition in all five epochs.
  This corrects proposal probabilities. Clipping, running normalization
  and policy changes still affect the learning update.
* [The audit](online_report.py) replays the proposal using the issue ticket
  of every reset, including incomplete paths at the cutoff. It checks
  the individual assignment, full per-lane sequence, proposal version,
  slot counts, weights at collection and failure coefficients in the loss.
  Report both raw and normalized failure ESS alongside safety, timeout,
  validation and the comparison with 53,000.

The follow-up confirmation, if needed, reserves new training pairs 74/75 and
76/77 and four new evaluation tables with seeds 2452000, 2452100, 2452200
and 2452300. The two positive differences and lower interval endpoint rule
in [the common protocol](SEARCH.md) apply. Exclude any state table or
outcome used to select the method from this replication.

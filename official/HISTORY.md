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

## Transfer to the zero-bonus control

After the ordinary zero-bonus training run, we applied the same fixed ratios
to its recorded slot counts. This diagnostic uses the 1,000-update training
trace from the first [screen](SEARCH.md), with no validation outcomes. We
kept the original score, 50% mixture and delayed online test unchanged.
Both training traces used workers 66/67 and the same initial assignments.
The new policy changed throughout collection. The projections below hold
those trajectories fixed, including action exposure on unfinished starts.

Of 4,557,733 completions, 49,575 were failures. On each worker the 82
most failure-prone slots by count, about 1% of its catalog, together
accounted for 12,897 failures across the two workers. Five slots had no
successful completion in this sample and contributed 1,381 failures.

| Proposal component | Mix | Raw failures | Failure ESS | Safety ESS after five | Timeout ESS | Failures weighted by other successes |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 0% | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Safety | 25% | 1.241 | 1.139 | 1.128 | 1.022 | 1.146 |
| Safety | 50% | 1.462 | 1.192 | 1.178 | 1.018 | 1.281 |
| Safety per action | 25% | 1.328 | 1.132 | 1.120 | 0.982 | 1.132 |
| Safety per action | 50% | 1.658 | 1.176 | 1.173 | 0.943 | 1.265 |
| Adjusted safety per action | 25% | 1.216 | 1.097 | 1.128 | 0.981 | 1.109 |
| Adjusted safety per action | 50% | 1.433 | 1.127 | 1.184 | 0.942 | 1.218 |
| All failures per action | 25% | 1.344 | 1.160 | 1.114 | 1.104 | 1.145 |
| All failures per action | 50% | 1.689 | 1.235 | 1.165 | 1.173 | 1.290 |

For the final column, if slot $i$ had $n_i$ completions and $f_i$ failures,
replace its failure count by $f_i(n_i-f_i)/(n_i-1)$. This gives a failure
more weight when a different observed completion at the same slot succeeded.
It gives zero weight to slots with no observed successes. It does not
estimate whether future policy updates could correct a failure. The table
uses ratios to uniform sampling at equal expected cost.

The chosen proposal projects 1.689 times as many raw failures and 1.235
times the failure ESS. Weighting failures by success on other attempts
reduces the projected raw ratio to 1.290. Observations from the earlier
run are used for this calculation only. The online test learns from its
own data and starts with empty history.

The [calculation](transfer_counts.py) uses [the same moment formulas](slot_projection.py)
summed by initial slot. See the [complete record](transferCounts.json).
From the training log directory, use the audited SearchOrdinaryS66U1000
summary alongside the raw training ledgers.

    ./pyfast "$a/test_transfer_counts.py"
    ./pyfast "$a/transfer_counts.py" "$root/target20" > transferCounts.json

## Equal-cost replay of the online run

This [secondary diagnostic](proposal_replay.py) will use training records from
the history arm alone. It will not affect training, screen nomination or
replication. A new policy can change both its failure rate and the distribution
of episode lengths, even without any resampling. To isolate the immediate
allocation effect, hold the observed histories and outcomes fixed.

Include each start at tick $t$ with $t\le T-350$, even if it finishes after
a probability update. Exclude later starts regardless of their outcome.
Use the worker and proposal version at issue as the stratum. Compare the
actual proposal $q$ with uniform $p$ and a second hypothetical proposal using
$\sqrt{\hat f(1-\hat f)/\hat L}$, with the same task smoothing, uniform
mixture and delayed cohort updates. Here $\hat f$ and $\hat L$ are the
smoothed failure probability and duration, respectively. A slot is flagged
if at least 32 observations and no successes were present in the completed
cohorts incorporated at the time of issue. That count is cumulative before
decay. This flag never removes a failure.

For an alternative $q'$ set $r=q'/q$ and $w=p/q'$. Use the actual cost
$B=\sum L$ of eligible starts in each stratum. With $C=B/\sum rL$, the
expected raw failures, first and second moments for the same expected cost
are $C\sum rF$, $C\sum rwF$ and $C\sum rw^2F$. Pool the moments over all
strata before computing ESS. For the actual proposal, check the raw issue
weights against the logged float32 coefficients. Separately report the
actual loss coefficients after PPO normalization on the complete rollout,
restricting the final tally to these same eligible starts.

The replay estimates changes in failure exposure and coefficient
concentration. It cannot predict how another sampler would have affected
future observations, PPO updates or validation success.

    ./pyfast "$a/test_proposal_replay.py"
    ./pyfast "$a/proposal_replay.py" "$root/target20" 66 1000 > historyReplay66.json

## Does the failure proposal also reduce the second moment of the advantage?

The [offline comparison](slot_advantage_report.py) is separate from the
training proposal and from the success criterion. It asks how concentrated
the per-action coefficients would be for a fixed set of outcomes and
advantage estimates. Squared advantages can reflect errors in the value
function as well as hard decisions. They omit the policy score vector,
temporal covariances, clipping and policy feedback. A smaller second moment
here does not establish a smaller gradient variance or better performance.

Use the [recorded advantages](SEARCH.md#advantage-normalization-diagnostic)
of the online reset run. For each episode let $H$ be the sum of squared
raw advantages over its actions. Use the same 1,600-tick cohorts and
300-update half-life as the failure proposal. Within task let $u$ be total
decayed $H$ divided by total decayed actions and let $d$ be the smoothed
mean duration defined above. For slot $i$, let $h_i$ be decayed $H$ and
$c_i$ decayed actions. The alternative sampling component is proportional to

$$
s_i = \sqrt{\frac{h_i+32du}{c_i+32d}}.
$$

Use half uniform probability within each task and the same 20% task
allocation. Revert to uniform for a task without any squared advantage.
Only raw advantages determine this [alternative](slot_advantage.py).
For every worker, update and task with nonconstant scores, record the
Pearson correlation over slots with the smoothed failure rate where defined.
Also count actual successes and failures on slots in the highest tenth of
the score during the subsequent validity of that ranking. Round the number
of slots down and break exact ties by slot index. Report the failure fraction
after correcting back to the target with the issuing weight.

The cohort starting at ticks 0–1,599 can have actions through tick 1,948.
The actual failure sampler uses it at start 1,950. The final batch for
its advantages finishes after the reset at 1,952, so the first eligible
new draw is **start 1,953**. Use this delay on every cohort. Do not drop
long episodes to update earlier. Include issued starts through the last
full-horizon opportunity, as in the equal-cost replay. Split each worker
at every change in either law.

For a candidate $q'$ in each stratum set $r=q'/q$ and $w=p/q'$.
Measure the second moment per action and divide by the squared step-weighted
mean for the scaled version.

$$
M=\frac{\sum r w^2 H}{\sum r L},\qquad
\bar w=\frac{\sum r w L}{\sum r L},\qquad
M_{\rm scaled}=M/\bar w^2.
$$

Average each statistic by the actual actions in its stratum. Repeat for
the squared standardized advantages, holding the recorded standardization
fixed. The actual PPO coefficients are normalized separately over each
worker rollout, including open episodes. Report their measured second
moment separately on the same eligible starts. All replays retain observed
histories, including how often each slot was visited.

    ./pyfast "$a/test_slot_advantage.py"
    ./pyfast "$a/slot_advantage_report.py" "$root/target20" 66 1000 \
        advantageHistory66U1000.json historyReplay66.json > slotAdvantage66.json

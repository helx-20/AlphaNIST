# Follow-up decisions for the five-task experiments

**Schedule change on 23 December 2026.** The owner requested [single-run development on larger evaluation sets](ITERATION.md) at 02:48 UTC, during the group 8 test. Complete group 8 under its existing rule. Pause the individual confirmations for later screens and the proposed run 31. Keep the registration below for the record. The next multi-seed tests are reserved for final validation.


The first four methods to complete independent tests did not meet the
[confirmation rule](SEARCH.md#confirmation). The [results table](RESULTS_CN.md)
retains each outcome. The two decisions below were made during the fifth
confirmation, with its evaluation outcomes still sealed.

## Repeating the first positive result

Report the first passing confirmation immediately. Then repeat that exact
method once with the same budget, reward, optimizer settings and comparator.
Order confirmations by completion. The first four completed in the order
1, 3, 4, 2. From group 5 onward each primary confirmation finishes before
the next is admitted. A group that nominates no method has no confirmation.

Reserve replication number 30 for this single additional test. Train the
method and ordinary PPO from update 53,000 for 1,000 updates on each of two
worker pairs, 186/187 and 188/189. Every run uses 262,144,000 environment
steps. Both methods in a pair share the initial state catalogs, materials and
first observations. Check the four new training catalogs and the four new
test banks against each other and every preceding reference table. Evaluate
the starting policy and all four endpoints on each bank, using seeds
2,480,000, 2,480,100, 2,480,200 and 2,480,300.

Use the same clean five-task success rate and the same paired interval.
Both training pairs must gain successes, and the pooled interval's lower
endpoint must exceed zero. Keep both rounds visible, regardless of outcome.
Do not pool rounds to rescue a failed test or try another seed pair in its
place. If the additional test fails, mark the first gain as unreplicated.

Repeated searches increase the chance of a favorable first result. The extra
test uses fresh data, but even this design cannot precisely estimate training
variability. Each interval resamples initial states for the trained policies
and is unadjusted for the number of configurations tried.

## Development screening after group 12

Groups 5 through 12 retain their registered rules. Starting with group 13,
use the same four training jobs to compare two candidates on two training
seed pairs each. Publish the candidate order before training. Match each
run to its existing ordinary PPO control from
[group 4](confirmVariants52.json) on the same eight-GPU host. Use workers
82/83 and 84/85 and the four previously opened banks with seeds 2,454,000,
2,454,100, 2,454,200 and 2,454,300. Their outcomes have already informed
method design, including the treatment of RJ45. All four banks now count as
development data.

For each candidate and pair, subtract the control's successful trials on
each bank. Report the eight differences, the two pair totals and the four
bank totals. Rank candidates by total gain across all eight cells. This
gives equal weight to the two pairs, four banks and five tasks because
each cell has 4,096 trials per task. Break ties in registered order. Nominate
only the leading candidate and only if its total gain is positive. There is
no task veto or minimum failure-count requirement.

A nomination still requires a separate confirmation with two new training
pairs and four new banks. Its decision rule is unchanged. The earlier
group 4 result remains in the record as originally evaluated.

## Group 13. Prioritizing imminent safety failures

The [top 2% rule](confirmTune53.json) had positive point estimates for both training pairs in group 5, with a pooled interval that included zero. Keep its allocation and change how states are ranked. Use the [frozen calibration](timingCalibration53.json) for the episode safety score $c$ and the conditional probability $h$ that a safety failure would occur within the next eight actions given that it eventually occurs. The original safety model labels every pre-action state in a safety-failure episode as positive.

1. `softtime` ranks by $c(0.125 + 0.875h)$. The floor retains some priority for more distant failures.
2. `producttime` ranks by $ch$, an estimate of near-term safety risk.

Every eight steps, use the same ranking for selecting high-risk sources and low-risk quartets within each task. The top 2% can split, with four children allowed in the top 0.5%. Retain three of each low-ranked quartet at random and multiply their weights by 4/3. Keep the return averaging, 1/4 minimum branch weight, uniform resets and ordinary PPO comparator. Neither network chooses policy actions. [Timing diagnostics](TIMING.md) motivated the scores. Only final clean success enters selection.

[Registered order and code](paired_groups.py) · [Launch and evaluation checks](paired_jobs.py) · [Frozen plan and independent tests](slate_confirm.py)

## Group 14. Returning information across a retention draw

The group 5 runs had 418,888 and 417,260 dropped lanes within rollouts. Each
represented a random choice among four low-risk lanes. Three continued, so
the first action preceding a retained lane accounted for about 0.48% of all
training steps. Counting back to the start of every rollout gives upper
bounds of 7.67% and 7.64% for the potentially affected fractions. Earlier
records omit the ages of retained lanes, so the exact fractions are unknown.

We test the original frozen safety score and two source fractions in order.
`retainbroad` uses 2% and `retainmean` uses 1%. Both inspect every eight
actions and retain three members of each low-score quartet. At a draw within
a rollout the original method bootstraps the dropped prefix from its current
value, so no later advantage crosses that edge. A retained trajectory passes
its full continuation to its own earlier steps. The inclusion probability for
each of the four is $\pi=3/4$.

Let $A_t$ denote a lane's possible unstandardized continuation advantage
at the draw. For fixed potential continuations, the original expected tail
passed to the preceding action is $\pi\gamma\lambda A_t$. We now multiply a
survivor's continuation by $1/\pi$ only when crossing this boundary backwards.
At distance $j$ in its preceding live prefix, the change on a retained lane
before standardization is

$$
\Delta A_{t-j}=(\gamma\lambda)^j A_t/3.
$$

The value target changes by the same amount. Both stop at a reset or a rollout
boundary. This adjustment leaves the stored target at the draw itself and all
later targets unchanged on fixed data. Advantage normalization still uses the
whole rollout. A lane with weight $4/3$ cannot be retained again before its
next reset. The child-averaging rule for a high-risk source is unchanged.

The adjustment restores the conditional mean of this one tail term. It leaves
the PPO loss weights unchanged and does not imply an unbiased PPO update.
For a fixed lane, draw-averaged squared error relative to the complete tail
increases from $A_t^2/4$ to $A_t^2/3$. For the sum over all four members,
the corresponding errors are the mean squared tail and $16/9$ times the
population variance of the four tails. We estimate these with the three
survivors' mean square and $4/3$ times their sample variance. These estimates
refer to a hypothetical draw with fixed potential continuations. In an actual
simulation the draw can affect later allocations.

[Code](survival_returns.py) records the survivor lanes, prefix lengths and raw
tail terms. It computes both recursions with the same rollout, bootstraps and
critic call. Only the corrected targets enter training. The [tests](test_survival_returns.py)
enumerate all four draws and check resets, batch boundaries, raw changes and
the distance between standardized advantages. Each hardware trial must also
match the per-rollout calculation from its saved survivor records.

## Group 15. Which low-risk lanes should release capacity?

In both candidates we keep the same high-risk rule as the top 2% arm in
group 5. Each check ranks eligible lanes within task by the frozen safety
probability. Only the choice of the low-score pool changes. From eligible
unit-weight lanes outside the reserved high end, choose the lowest sums of
safety and pure timeout probabilities. Both values come from one evaluation
of the existing three-class model. Break ties in the same order as the old
safety-only pool. Choose one member uniformly per quartet to replace. A
survivor has weight 4/3. The source retains its usual weight split across
children.

The first candidate, `protect`, uses the original prefix rule. The second,
`protectret`, includes the group 14 continuation correction. The comparison
between these two arms holds low-end selection fixed. The corresponding
safety-only policies are `broad` and `retainbroad`. The comparison
to group 14 shares the same development seeds and tables. The group 5
replication used different seeds and tables, so it cannot isolate the
effect of this change.

### What the lottery could displace

We [replayed the lottery](pool_replay.py) on the unmodified natural paths
at 53,000 and 54,000. Each row covers 96 checks at steps 352 through 1,112.
The first two rows treat every positive-age lane as eligible at every check.
The other rows make a lane ineligible for the rest of its episode after a
lottery and reduce the weight of a source after splitting. Replacements never
enter the replay. As eligibility changes, source counts can change as well.

| Eligibility | Policy | Timeout starts in pool | Expected timeout starts drawn | Timeout starts drawn | Safety starts drawn |
|---|---:|---:|---:|---:|---:|
| Unit weight | 53,000 | 40 → 15 | 24.94 → 5.39 | 24 → 3 | 8 → 8 |
| Unit weight | 54,000 | 47 → 12 | 33.72 → 5.62 | 35 → 5 | 4 → 5 |
| Track eligibility | 53,000 | 62 → 18 | 15.50 → 4.50 | 13 → 3 | 25 → 19 |
| Track eligibility | 54,000 | 76 → 23 | 19.00 → 5.75 | 21 → 7 | 10 → 9 |

Each cell compares safety-only selection with the sum of both risks. An
episode entering the lottery $n$ times has probability $1-(3/4)^n$ of at
least one draw. The realized columns use matched random draws at the same
time, task and quartet number. These outcomes describe the subsequent
natural paths, including episodes already in progress at the first check.
The [record](poolReplay53.json) also separates episodes starting within the
inspection window, repeats and task counts. Safety scores are stored GPU
values. Timeout probabilities were reconstructed on CPU from saved inputs.
Using CPU scores for both terms changes one pool count at 53,000. Both
probabilities come from the GPU during training.

These results suggest that including timeout risk can spare more stalled
paths. Whether retaining those paths helps the policy is a separate
question. We use the same final five-task success criterion as before.
[Training audit](protected_pool.py) · [Tests](test_protected_pool.py)

## Group 16. Stabilizing the mix of simultaneous resets

We keep the first batch identical to ordinary PPO. When $n$ lanes reset at
a subsequent step, we draw one point independently within each interval
$[i/n,(i+1)/n)$ and assign those points to lanes with an independent random
permutation. The draw and permutation use separate random streams. Neither
changes the policy's random generator. Conditional on the reset set, each
physical lane has the intended marginal proposal. Lanes within a step are
dependent.

* `strata` uses the uniform target with slots sorted by task, start type and
  slot number. Every importance weight equals one.
* `stratarisk` uses the history proposal, a half-uniform mixture with a
  delayed estimate of the square root of failures per action. Within each
  task, order slots by proposal mass divided by target mass, then by slot
  number. Each lane keeps its original target-to-proposal ratio until the
  next reset.

On [earlier history draws](resetNoise66.json), stratifying by task and
relative priority would have removed an estimated 83.9% of the conditional
variance of the number of high-priority starts but only 2.8% of the
variance of weighted failures. Those estimates use retrospective window
averages and do not describe training variance. The [earlier unstratified
history arm](confirmHistory45.json) lost 87 and 54 successes in its two
independent comparisons on different seeds and test data. It is historical
context only. The decision here compares each candidate with the matched
ordinary PPO controls.

[Sampling and replay](reset_strata.py) · [Boundary and rollout tests](test_reset_strata.py)

## Group 17. Slot priors with a 900-update half-life

The [first positive independent confirmation](confirmMemory53.json) changed the
half-life to 900 updates. The 300-update method lost both of its earlier
comparisons. Training seeds and evaluation banks also changed. On the same
histories the two laws are close in [total variation](MEMORY_REPLAY.md). The
separate repeat of the long method was registered before this design. Its
training and evaluation results were unavailable when choosing these two
variants.

Keep the 900-update decay, delayed closed cohorts, half-uniform mixture,
equal task probabilities, full PPO loss weighting and ordinary controls.
Use the following order for the two-pair, four-bank development comparison.

1. `weaklong` uses a task prior equivalent to eight episodes per slot.
   The score is the square root of the smoothed failure rate divided by the
   smoothed duration, with both rates inside the square root.
2. `celllong` uses the task and start-type prior from group 8. Smooth each
   type toward the task and each slot toward its type using 32 episodes at
   both levels. The score is $\sqrt{f(1-f)/\ell}$, where $f$ and $\ell$
   are the resulting failure rate and mean number of steps.

The first arm tests weaker shrinkage. The second combines two changes from
the development leader of group 8. There is no claim that this comparison
isolates their effects. Both use training code `8f60314`.
Selection and any subsequent confirmation use the rules above. Neither
training failure counts nor effective sample sizes decide the outcome.

[Score implementation](slot_prior.py) · [Delayed updates](online_starts.py) · [Checks](test_long_prior.py)

## One additional replication across groups 8 through 17

This rule was set after group 7 finished, while the four endpoint models
for group 8 were still training. Groups 8 through 17 offer up to ten more
chances to pass the two-pair comparison. Each may nominate at most one
candidate. In **group number order**, take the **first** one that passes
its independent comparison. If none passes, there is no additional test.
For each earlier group, require either its original non-nominating development
report or both its nomination and its completed, unsuccessful confirmation.
A missing result cannot count as a rejection. Report how many groups were
screened, how many reached confirmation and which one triggered the test.

Reserve run 31 for that single replication. Keep the same training code,
configuration, host, starting policy and optimizer at update 53,000.
Use the same 1,000 updates of 262,144 environment steps per update and
match ordinary PPO to the selected method on workers 190/191 and 192/193.
Use four fresh evaluation banks with seeds 2,481,000, 2,481,100, 2,481,200
and 2,481,300, 20,480 trials per model on each. Keep the uncapped training
actions and stochastic evaluation with factor 0.9 and a 15-second limit.
Preserve the actual order of all prior admissions for disjointness checks,
including the eight tables of run 30, even if the nomination order skips
a group.

The endpoint is the five-task mean of clean successes at update 54,000.
Both pairs must gain successes and the lower endpoint of the paired 95%
interval over initial-state slots must exceed zero. Report both rounds
separately. No replacements, no pooling with the result that triggered the
test and no second choice from this family. The [earlier additional test](confirmRepeat53.json)
of group 6 remains a failed replication. The intervals describe test sampling
with fixed trained policies. They do not cover retraining variability or
adjust for the number of methods explored.

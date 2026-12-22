# Follow-up decisions for the five-task experiments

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

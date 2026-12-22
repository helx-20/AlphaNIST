# Do adaptive initial states and safety splits work better together?

We use the same starting policy, optimizer, official reward, zero entropy bonus,
uncapped training actions and simulator budget as the [ordinary comparison](PARALLEL.md).
We change only which initial states are drawn and where environments are copied.
No proposed policy action is scored or selected by the sampler.

## Four candidates in tie order

| ID | Adaptive probability within task | Copy capacity | Raw weight ceiling |
|---|---:|---:|---:|
| blendlow | 25% | 25% | 16/9 |
| blendhigh | 50% | 25% | 8/3 |
| widelow | 25% | 50% | 8/3 |
| widehigh | 50% | 50% | 4 |

For each of five equally probable tasks, mix a uniform draw with the
[history proposal](HISTORY.md). The history estimate has a half-life of
300 policy updates. Group starts by time of issue in windows of 1,600 actions.
Close the entire cohort after the maximum remaining lifetime of 350 actions.
The first two changes take effect at actions 1,950 and 3,550. Use the original
proposal ratio throughout each retained episode, including its descendants.

Use the [safety model and allocation rule](SCORE.md) every action. Divide
the safety score by the product D of realized branch counts along the current
path for both requests and priorities. D starts at one and never exceeds 32.
For n available initial states in a task, replace at most floor(n/4) or
floor(n/2) by copies. If m are replaced, each of the others has an initial
weight multiplier of n/(n−m). Common prefixes use the average of branch returns.

The raw weight of a transition is (p/q) × n/(n−m) ÷ D. It may be below 1/32
when q exceeds p. The history of a particular slot uses only 1/D per leaf.
A retained start contributes one vote across all descendants, including those
that terminated before another branch split. Discarded draws get no vote.
[Independent replay](blend_report.py) reconstructs every draw, update and
per-action coefficient. Check both distribution changes during four excluded
128-update pilot runs with workers 966 and 967.

## Assessment

Each run uses 1,000 updates of 8,192 environments for 32 actions, starting
at 53,000. Use workers 66 and 67 for development, 4,096 evaluation episodes
per task on bank 8741, stochastic actions, a factor of 0.9 and 15 seconds.
Select by five-task mean clean success at 54,000. Compare with the pinned
ordinary PPO model on the same host. Report all four outcomes. Take only the
highest strictly positive difference in the table order above. If there is
no positive difference, end this comparison. Report paired differences from
the earlier split-only and history-only runs on this host as secondary
diagnostics. These cannot change the selection.

The [scoring script](blend_study.py) fixes worker pairs 94/95 and 96/97 and
four unused tables with seeds 2457000, 2457100, 2457200 and 2457300. Test the
selected setting against newly trained ordinary policies on the same tables.
Use the [replication rules](SEARCH.md). Both differences must exceed zero
and the paired interval on their average must have a positive lower bound.
This interval covers evaluation sampling for those policies. Further
independent tests are useful given repeated parameter searches.

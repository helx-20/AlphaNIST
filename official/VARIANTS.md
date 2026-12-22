# Branch capacity and delayed advantage sampling

## Design fixed before reading the four evaluations

The only screening measurement is five-task mean clean success after
1,000 updates. The comparison uses the ordinary PPO run of the
[parallel study](PARALLEL.md) on the same machine. Start from the same
53,000 checkpoint, train with the original reward and zero entropy bonus,
and leave training actions uncapped. Each arm uses workers 66 and 67,
the same catalogs and materials and 262,144,000 new simulator actions.
The repeated development bank uses seed 8741, 4,096 episodes per task,
15 seconds and the 0.9 limit. Only environmental sampling varies.
Rollout weights affect the full PPO loss. No policy action is selected
by a risk score.

### Candidates in tie order

| ID | Rule | Maximum added copies per task and tick |
| --- | --- | ---: |
| quarter | safety score c | floor(n/4) |
| mass | c/D | floor(n/2) |
| thin | c/D | floor(n/4) |
| rms | historical root mean squared advantage by slot | 0 |

Here n is the number of new starts available in that task before
thinning. D is the product of all previously realized fan counts along
the source path, initially one. Both the request and the priority use
the indicated score. The three branching rules share the scales,
tie breaks, per-event fan limit of eight, path limit of 32 and
prefix return averaging of the [per-action design](SCORE.md).
If m copies are allocated, each retained new start gets initial weight
n/(n−m). An original branch and its copies share their parent's weight
equally. This limits compensation to 4/3 for quarter and thin and to
2 for mass. Record all duplicates and check the total weight over
completed and live leaves of each retained start.

The last entry uses the [advantage proposal](HISTORY.md) online.
Within each task mix uniform and score-proportional sampling equally,
using raw squared advantages before normalization. Delay every
1,600-tick cohort until its full horizon and GAE calculation are
available. The first learned proposal may serve start 1,953.
Keep the target at one fifth per task and uniform within task.

### Decision

Nominate only the greatest positive net success count over ordinary
PPO. Use table order for exact ties. Stop this slate if none is
positive. No substitution after an unsuccessful confirmation.
The original score, mean and history trials do not enter this
selection. Failure rates, effective sample sizes, distribution of
copies and individual task results are diagnostics only.

For the nominee, retrain against ordinary PPO in two new pairs
(82/83 and 84/85). Freeze the choice and hashes before using the four
fresh test banks with seeds 2454000, 2454100, 2454200 and 2454300.
Require both pairs to have positive success differences and the
pooled paired 95% lower bound to exceed zero. Resample matched slots
within tasks with both training pairs kept together. This interval is
conditional on the fitted policies. Two training pairs cannot quantify
training variation precisely.

# Does a gain transfer to other continuation catalogs?

The [matched half-life diagnostic](DECAY.md) compares nine policies on five
opened evaluation banks. Here we keep those nine checkpoints fixed. For this
additional diagnostic we compare gains on the catalogs used during the
1,000-update continuation with gains on the other two pairs' catalogs. The six
catalogs are development data. No score from this diagnostic can nominate
a candidate or alter an independent test.

## Six tables and nine endpoints

The ordinary, 300-update and 900-update runs within each training pair have
the same two catalogs. Reuse all 8,192 slots in each catalog, including the
task, start type, exact state and slot order. Check the six catalogs against
each other and the five existing evaluation banks by task and state. Count
the slots with at least one simulated action in each training record. A
catalog match concerns the stored starting state. Materials, the stochastic
actions and the evaluation trajectory are not copied from training.
A different catalog is disjoint from the continuation catalogs of the model
being evaluated. It need not be novel to the earlier 53,000 updates.

| Training pair | Workers | First evaluation seed per bank |
|---|---|---|
| A | 66 and 67 | 3,650,000 and 3,650,100 |
| B | 70 and 71 | 3,650,200 and 3,650,300 |
| C | 72 and 73 | 3,650,400 and 3,650,500 |

Run the original stochastic evaluation with the 0.9 limit for 15 seconds.
Within each bank, use the same device, eight consecutive seeds, slot order
and initial observations for all nine policies. Verify 4,096 trials per task.
Require no excluded trial. Record any launch failure before retrying.
This is 54 evaluations of 20,480 trials, or 1,105,920 trials total.

## Matched contrasts

For each trial on a catalog held by training pair $i$, compare the method
and ordinary PPO trained with pair $i$. Subtract the average of the same
contrast for pairs $j$ and $k$ on that very trial. With $d$ denoting a
difference in clean success indicators, the quantity of interest is

$$
g = d_i - (d_j + d_k)/2.
$$

Average within a bank and task, then over the five tasks and six banks with
equal weights. This gives every bank equal weight on each side. A positive
gap means a more favorable difference on the model's own continuation
catalogs. Report both sides and the gap. Compute this for 900 versus ordinary,
300 versus ordinary and 900 versus 300. Also show the own-minus-other
contrast for ordinary PPO alone to identify a shared effect.

Resample whole observed slots with replacement 5,000 times within each bank
and task. Keep repeated trials, all nine policies and both sides of the
contrast together. Calculate each gap before taking its percentiles.
Report per-pair and per-bank contributions as diagnostics. These intervals
do not capture variation from training again. The comparison is conditional
on the chosen tables and fixed checkpoints. It cannot establish a cause of
a change in success, and a small difference on its own cannot establish
equivalence.

[Catalog manifest](familiarDesign53.json) · [Data checks](familiar_data.py) ·
[Paired comparisons](familiar_score.py) · [Boundary tests](test_familiar.py)

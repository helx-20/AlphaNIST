# Matched comparison of the history half-life

This is a development diagnostic on the original machine. In two independent
rounds, a 300-update half-life lost against ordinary PPO and a 900-update
half-life won. Both the training seeds and the evaluation banks changed.
See [the original comparison](LONG_MEMORY.md) and the [sampling replay](MEMORY_REPLAY.md).
The present runs compare the two laws with matched seeds.

## Design fixed before filling the missing runs

Use the existing ordinary PPO endpoints for workers 66/67, 70/71 and 72/73,
plus the existing 300-update endpoint for 66/67. Fill the five missing
entries in the following order. All new runs use revision `9fe5345`.

| Training workers | First new run | Second new run |
|---|---|---|
| 66/67 | 900 | already have 300 |
| 70/71 | 300 | 900 |
| 72/73 | 900 | 300 |

Every arm starts at 53,000. Each receives 1,000 updates at 262,144 actions
per update. Keep the original reward, zero entropy coefficient, full weighted
PPO loss, uniform tasks and uncapped training. For both history arms, half the
within-task law is uniform. The rest uses the square root of the ratio
of smoothed failure probability to smoothed mean length with the 32-episode
task prior. The only intended change between these arms is the decay rate.
The first revised law applies to starts at tick 1,950. At that point
there is no older information to discount.
Report agreement of the initial observations and opening catalogs. Record
any divergence before the second refresh at 3,550 as a limitation on
interpreting the contrast. The physics engine and trainer need not retrace
a bitwise trajectory.

Evaluate the nine endpoints under the stochastic 0.9 cap for 15 seconds on
five already opened banks, 8,741 and 2,454,000, 2,454,100, 2,454,200, 2,454,300.
Keep all 20,480 trials per bank and model. Four existing scores on 8,741
are known. Reuse them only after verifying the records against the checkpoints,
initial observations and slot order. Evaluate all nine models on the other
four banks. The controls there from group 4 use different training seeds.

## Interpretation

The primary difference is five-task clean success with 900 minus 300,
averaged equally over the five banks and the three training pairs.
Also report each arm against ordinary PPO. Use the same 5,000 paired
whole-slot resamples for all models within each task and bank. Count
the direction as consistent in these three pairs only if the three
differences have the same strict sign and the 95% interval for their
mean excludes zero. Otherwise report that the comparison could not
resolve a stable difference. The interval does not cover training
variability.

These banks and seeds have informed method design. This diagnostic cannot
nominate a method, substitute for the separate replication or alter any
[confirmation decision](FOLLOWUP.md). Publish all nine entries regardless
of sign.

## Secondary check registered before filling the five runs

In the [post-hoc inspection](MEMORY_CELLS.md), starting near a grasp of the
large gear was the only one of 35 cells with a positive difference in all
four training pairs using the 900-update law. Report this cell separately
in the matched comparison. Give its trial count, the three per-pair changes
in successes, and the contribution of the cell and its complement to the
overall difference. Use the same samples and denominators as for the primary
contrast. Show all 35 cells in the supporting data. This diagnostic uses
previously observed data. It does not affect the primary decision.

# Tuning risk sampling with fixed PPO settings

## Interval and rank cutoff

Use the second node's [ordinary control](parallelStudy.json) at 54,000.
Keep its 53,000 start, Adam state, zero entropy coefficient, original
reward, 66/67 workers, catalogs, uncapped training and 262,144,000 new
simulator actions. Use the same development bank 8741 with 4,096
stochastic trials per task, the 0.9 execution limit and 15 s timeout.
The previously observed eight-step mean treatment is a reference only.

| ID | Check every | Eligible fraction | Four-way fraction |
|---|---:|---:|---:|
| pulse | 4 steps | 1% | 0.25% |
| sparse | 16 steps | 1% | 0.25% |
| narrow | 8 steps | 0.5% | 0.125% |
| broad | 8 steps | 2% | 0.5% |

Round down within each task at every check. For two-way and four-way
branching respectively the source limits are floor(n/k) and floor(n/4k),
with k of 100, 100, 200 and 50. A four-way source already counts against
the total source limit. Require unit weight for a four-way split. A
half-weight lane can split in two again. New reset states are excluded.
For each new copy use a separate set of four low-ranked unit-weight
lanes, keep three uniformly and assign them weight 4/3. Store each
inspection's population and check both limits using realized events.
Averaging the child returns affects only the common prefix. The original
and copies each receive their own independently sampled actions.

For this slate, nominate the single greatest positive success difference
against ordinary PPO, in table order for exact ties. Use the five-task
mean at 54,000 only. Stop the slate if none is positive. No runner-up
substitution. The nominee and ordinary PPO each start again from 53,000
in new worker pairs 86/87 and 88/89. Use separate tables with seeds
2455000, 2455100, 2455200 and 2455300. Both differences must be positive
and the lower bound of the paired 95% interval of their average must
exceed zero. Follow the [original confirmation procedure](SEARCH.md).
Report all slates and failed attempts. A nominal paired interval covers
evaluation draws conditional on these policies. It does not address
the number of slates or estimate training variation.

# Which RJ45 starts receive copies?

Starts near assembly produced **54.4% and 50.1% of additional copies** in two independent replication studies. They accounted for only 10.4% and 10.2% of closed starts in the matching ordinary PPO runs. In the second study, 98.3% of those copies began before the original episode had completed 32 actions. The mean age at copying was 4.42 actions.

![RJ45 simulator copies, loss shares and paired outcomes](copyAllocation.png)

[中文图](copyAllocationCN.png) · [Replication rules](SEARCH.md#confirmation) · [All five tasks](SAMPLING.md#what-the-extra-copies-cost)

## What changed for starts near grasp?

This group lost 9, 26, 10 and 14 successes across the four comparisons. The combined 59 additional failures include one more safety failure through action five, 26 more later safety failures and 32 more pure timeouts. This breakdown prompted a check for displacement by the large number of copies near assembly.

The number of independent episode starts fell across all RJ45 start types. The share of closed starts near grasp changed from 23.09% to 23.05% and from 23.17% to 23.16%. The corresponding shares of PPO loss coefficients changed from 30.27% to 30.22% and from 30.68% to 30.80%. Thus a large shift in this group's relative loss weight does not explain the deficit. Repeated visits to correlated states could still affect learning. These comparisons use a shared policy and cannot isolate that mechanism.

## Counting rules

* Each study uses two independent training pairs. We pool counts over those two pairs. The reference and treatment share initial training catalogs within each pair. Training and evaluation catalogs are disjoint. The studies use different seeds and separate evaluation tables.
* A closed start has no descendant still active at the cutoff. Copies count added trajectories. Steps on copies are a fraction of training actions within the row. An existing trajectory stays in its original category when it produces another copy. Age counts actions already taken along the full path at the time of copying. Below 32 is the fraction of copies with age less than 32.
* For the loss shares, sum the rollout-normalized PPO coefficients over actions. Each worker normalizes its own 32-action rollout across all tasks. The figure divides the sum for a family by the sum for the full RJ45 task. These coefficients cannot reveal gradient magnitudes.
* Net 1 and Net 2 are additional clean completions on the same evaluation trials. Early, Later and Timeout give **changes in failure counts**, pooled over both pairs. Early ends by the fifth action. Safety takes precedence over timeout. The three changes sum to the negative of the two net values combined.
* We inspected the families after evaluation. The primary result remains mean clean success across all five tasks. These tables do not change which runs qualify.

## Per-action risk, half capacity

[Pair 1 training](copyScore78Cells.json) · [Pair 2 training](copyScore80Cells.json) · [Paired evaluation](confirmScore49Cells.json)

| Start family | Closed, ordinary | Closed, split | Copies | Steps on copies | Mean age | Below 32 | Test trials per pair | Net 1 | Net 2 | Early | Later | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| start_random | 399,278 | 179,803 | 106,042 | 37.13% | 38.08 | 72.95% | 3546 | -10 | -32 | 0 | 10 | 32 |
| start_assembled | 339,756 | 152,627 | 18,503 | 58.21% | 25.34 | 70.28% | 2862 | 0 | -7 | 0 | 7 | 0 |
| start_near_assembled | 190,640 | 85,477 | 410,708 | 83.92% | 11.94 | 93.54% | 1685 | -27 | 0 | 15 | 0 | 12 |
| start_pick | 134,633 | 60,493 | 14,189 | 20.12% | 55.84 | 45.34% | 1387 | 9 | -19 | 0 | 17 | -7 |
| grasped_near_goal | 169,547 | 76,029 | 18,201 | 24.87% | 50.26 | 46.06% | 1543 | -2 | -2 | 0 | 9 | -5 |
| start_grasped | 171,998 | 77,166 | 22,951 | 32.49% | 64.01 | 20.76% | 1615 | 1 | -1 | 1 | -3 | 2 |
| start_near_grasped | 422,015 | 189,230 | 164,154 | 49.17% | 24.03 | 83.31% | 3746 | -9 | -26 | 1 | 17 | 17 |
| Total | 1,827,867 | 820,825 | 754,748 | 54.69% | 21.9 | 83.59% | 16384 | -38 | -87 | 17 | 57 | 51 |

## Risk divided by path product, quarter capacity

[Pair 1 training](copyHostThin82Cells.json) · [Pair 2 training](copyHostThin84Cells.json) · [Paired evaluation](confirmVariants52Cells.json)

| Start family | Closed, ordinary | Closed, split | Copies | Steps on copies | Mean age | Below 32 | Test trials per pair | Net 1 | Net 2 | Early | Later | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| start_random | 400,493 | 295,196 | 54,041 | 15.63% | 27.24 | 75.95% | 3508 | -23 | 11 | 0 | 3 | 9 |
| start_assembled | 348,837 | 257,146 | 7,546 | 22.21% | 22.59 | 78.12% | 3051 | 3 | 0 | 1 | -1 | -3 |
| start_near_assembled | 188,109 | 138,599 | 184,251 | 58.57% | 4.42 | 98.31% | 1793 | 15 | -20 | 5 | 0 | 0 |
| start_pick | 145,207 | 107,256 | 8,659 | 7.71% | 35.44 | 60.53% | 1242 | 2 | -11 | 0 | 5 | 4 |
| grasped_near_goal | 166,815 | 122,763 | 7,497 | 8.81% | 40.23 | 46.78% | 1529 | -2 | -5 | 0 | 8 | -1 |
| start_grasped | 162,004 | 119,450 | 7,360 | 7.64% | 40.24 | 49.97% | 1496 | 0 | -1 | -1 | 7 | -5 |
| start_near_grasped | 425,667 | 313,523 | 98,213 | 25.77% | 12.3 | 91.81% | 3765 | -10 | -14 | 0 | 9 | 15 |
| Total | 1,837,132 | 1,353,933 | 367,567 | 26.14% | 12.43 | 89.96% | 16384 | -15 | -40 | 5 | 31 | 19 |

## Reproduction

[Training reconstruction](copy_cells.py) follows every segment from its physical birth and checks totals against the original copy summaries. [Paired counts](replication_cells.py) check all slot, task and start-type identities and the two transitions between failure and success. [The figure](copy_plot.py) reads the archived summaries and verifies their model and source digests.

    python copy_plot.py . copyAllocation.png
    python copy_plot.py . copyAllocationCN.png --zh

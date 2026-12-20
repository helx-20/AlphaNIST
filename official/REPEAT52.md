# Does failure recur at the same starting state?

## Design

We froze the ordinary policy at update index 52000. Its 20,480 validation episodes on bank 8741 contained 276 failures. We took all 276 source records plus a random sample of 276 successful records matched by task count. The primary comparison preserves the mix of tasks among failures. It cannot estimate unconditional validation failure rates.

The panel maps each record to its original frozen state slot. Each record runs once per batch with stochastic actions, a 0.9 execution cap and a 375-step horizon. We use 30 fresh action seeds (402000 through 402029). Each batch has 256 lanes per task. The 728 extra lanes are excluded from all comparisons. Safety termination overrides success. Solver faults exclude the whole affected episode.

The two groups contain 231 and 265 distinct slots, with 14 shared. The primary estimate gives each source record equal weight when there are no exclusions. Intervals use 5,000 bootstrap draws within tasks, resampling a slot jointly across both groups. We standardize to the original number of records per task and group before aggregating valid counts. Intervals are pointwise and conditional on this policy and panel design.

## Results

|Task|Prior failure|Prior success|Difference in points [95% interval]|
|---|---:|---:|---:|
|gear_mesh_large|558/1860 (30.00%)|23/1860 (1.24%)|+28.76 [+16.59, +41.52]|
|peg_insert_16mm|293/1200 (24.42%)|3/1200 (0.25%)|+24.17 [+7.35, +37.40]|
|peg_insert_12mm|99/930 (10.65%)|5/930 (0.54%)|+10.11 [+4.27, +17.00]|
|rod_insert_8mm|41/720 (5.69%)|2/720 (0.28%)|+5.42 [+2.08, +9.56]|
|rj45|590/3570 (16.53%)|95/3570 (2.66%)|+13.87 [+8.67, +19.16]|
|Matched mix|1581/8280 (19.09%)|128/8280 (1.55%)|+17.55 [+12.98, +21.74]|

All 16,560 selected reruns were valid. Across 30 batches the initial observation digest was identical. The replay lanes differ from the original evaluation lanes. Compared to the source records the largest differences in radial distance, height and tilt were 5.78e-6 m, 1.50e-8 m and 6.63e-5 rad respectively (rounded up). This is a replay of frozen bank slots with small numerical differences from the source observations.

Giving every distinct slot equal weight within its group yields 13.75% versus 1.55%. Removing the 14 overlapping slots yields 19.78% versus 1.26% by record. Reweighting the success group to match the task and start-type composition of the failure group gives 1.93%. Some cells contain just one reference record, so this last check is descriptive.

Among 201 slots with exactly one original failure, 125 failed again at least once (612/6,030 reruns, 10.15%). Among 30 slots with multiple original failures, 29 failed again (969/2,250 reruns, 43.07%). Exposure counts varied in the source bank.

Failure history is informative under this frozen policy. Most attempts even from previously failed starts succeeded. The selected groups yielded 18.91 versus 2.20 failures per 10,000 first-episode steps. This retrospective contrast uses observed outcomes and cannot predict the gain of an initial-state classifier over adaptive training. Keep this evaluation bank separate from model fitting and sampling.

Matching a bank slot fixes the stored asset poses, velocities and variants. The bank does not encode startup friction. Replay lanes may differ in material properties as well as policy noise.

## Reproduction

Run evaluate.py with the original frozen bank and model, REPEAT_SOURCE pointing to valid-52000.json, LANES=1280, FIVE_SECONDS=15, EVAL_SEED=352000, NIST_CAP=0.9 and NIST_REWARD=five. Then run repeat_report.py with the source JSON, replay JSON, model and bank as positional arguments. See repeat52_stats.json for input hashes and counts.

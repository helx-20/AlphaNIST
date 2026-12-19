# Five-task fixed-bank evaluation

Each update uses 4,096 environments × 32 steps. One shared policy per training condition uses the five task-specific rewards. Each evaluation draws 32,768 starts per task with replacement from the same 8,192-slot mixed bank, with stochastic actions and seeds 7341–7404. All 64 initial observation hashes matched across all eight evaluations. No solver faults were excluded. Success requires completion without a safety failure.

| Updates | Train cap | Execution cap | Mean success | Speed flags |
|---:|---:|---:|---:|---:|
|25,000|off|off|80.00%|1,301|
|25,000|0.9|0.9|81.41%|33|
|30,000|off|off|81.12%|1,111|
|30,000|off|0.9|81.66%|7|
|30,000|0.9|off|13.90%|140,375|
|30,000|0.9|0.9|82.02%|27|
|35,000|off|off|81.33%|1,307|
|35,000|off|0.9|81.96%|4|

At 30,000 updates, adding the output cap to the uncapped checkpoint yielded 888 extra successes (+0.542 percentage points, paired 95% interval +0.453 to +0.626). With capped execution, the capped training run gained another 596 (+0.364 points, +0.189 to +0.537). This comparison uses one run per condition. Intervals resample initial slots within each task and omit training seed variability. Removing the cap from the capped model severely degraded performance.

For the uncapped model running with the cap, at least one of seven raw arm commands exceeded the 0.9 threshold on 3.91% of steps and the 1.0 threshold on 0.30%. These are command statistics along capped trajectories. The speed flags measure actual joint speed.

In five7341_results.json, arm0 and arm1 use matching execution with training cap off and 0.9 respectively. Cross entries invert the execution setting. Index N denotes N+1 updates. See paired_five.py and five_report.py for aggregation. RJ45 remains near 19% with almost all successes from aligned starts.

Per-task speed, contact, bounds and timeout flags can overlap. Each paired count assigns a single outcome in priority order from speed to contact, bounds, success and finally timeout. For example, cross1 had 854 contact flags, of which 190 were classified as contact after accounting for speed.

At 35,000 updates (4,587,520,000 steps), the normally trained model gained 1,036 successes with the 0.9 execution cap (+0.632 percentage points). Keeping that execution setting fixed across 30,000 and 35,000 updates gave 497 additional successes (+0.303 points, paired 95% interval +0.146 to +0.467). Task rates in order were 95.92%, 98.18%, 97.83%, 98.47% and 19.40%. RJ45 alone contributed 26,110 of 29,556 failures through timeout. The capped training branch has been discontinued.

## 15-second follow-up at 35,000 updates

With the same uncapped training checkpoint and execution cap 0.9, 134,397 of 163,840 trials succeeded by step 350 in the longer run. Another 117 succeeded in steps 351–375, yielding 82.10% overall (+0.071 percentage points within the run). RJ45 gained only 3 successes, from 6,346 to 6,349 of 32,768 (19.38%). All 64 batches matched on initial observation hashes with the original 14-second run, but 3,387 success indicators differed at step 350. The net difference of 230 successes across runs includes 113 from this earlier drift. See horizon35.json for the per-task breakdown.

## Official reward continuation

The shared policy switched to the official reward after 36,401 updates. Training remained uncapped. All rows below use a 15-second horizon and a 0.9 execution cap on the same mixed bank. Each task has 32,768 valid trials per row. See five15_results.json for the corresponding hashes, task summaries and paired comparisons.

| Total steps | Official updates since switch | Gear | Peg16 | Peg12 | Rod8 | RJ45 | Mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
|4,771,151,872|0|96.31%|98.62%|98.25%|98.61%|19.54%|82.26%|
|4,902,223,872|1,000|96.68%|98.65%|98.18%|98.72%|19.61%|82.37%|
|5,033,295,872|2,000|97.46%|98.57%|98.33%|98.41%|19.80%|82.51%|
|5,111,939,072|2,600|97.44%|98.56%|98.34%|98.64%|19.86%|82.57%|
|5,242,880,000|3,599|97.36%|98.54%|98.62%|98.77%|20.66%|82.79%|

The 1,000-update check gained 170 successes (+0.104 percentage points, paired 95% interval −0.028 to +0.235). This interval includes zero. For RJ45, near-assembled successes rose from 103 to 124 of 3,131. The five start types outside aligned and near-assembled still produced zero successes in 23,243 trials. These comparisons track progress and cannot isolate the effect of the reward switch from further training.

After 2,000 official updates, there were 411 more successes than at the switch (+0.251 percentage points, paired 95% interval +0.112 to +0.395). Gear accounted for 377 of the net increase. Of 6,489 RJ45 successes, 6,320 came from aligned starts, 168 from near-assembled starts and one from start_grasped. Contact failures across tasks fell from 2,303 to 1,939 while speed failures increased from zero to eight.

At 2,600 updates the mean had gained 0.306 percentage points since the switch (paired 95% interval +0.166 to +0.445). The smaller difference from 2,000 updates was +0.056 points (−0.056 to +0.164). RJ45 successes included 16/3,131 grasped near goal and 10/2,947 already grasped. Neither group exceeded 1% on uniform evaluation despite high success among adaptively sampled training episodes.

After 3,599 official updates the mean rose by 0.526 percentage points from the switch (862 additional successes, paired 95% interval +0.362 to +0.703). RJ45 gained 368 successes. Aligned starts changed from 6,299 to 6,292 successes, near-assembled from 103 to 216, grasped near goal from 0 to 200, and already grasped from 0 to 62. Random, pick and near-grasped starts still had zero successes across 17,165 trials. The 16 mm peg lost 26 successes while the other four task counts increased. These are comparisons along a single training run.

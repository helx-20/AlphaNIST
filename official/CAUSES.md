# Ranking safety failures separately from timeouts

## What changed

Freeze the five-task policy at update 53,000. The [binary score](risk53000x20.json) predicts any failure. The [three-class model](risk53000cause20.json) predicts clean success, a safety failure or a timeout without success. A safety flag means abnormal termination, excessive contact force or leaving the allowed workspace. It takes precedence over any simultaneous success or timeout. Every pre-action observation inherits the episode's final class. No action candidates enter the ranking.

Both fits use the same 819,200 training episodes from 20 disjoint catalogs, architecture up to the output layer, seed 731, optimizer and validation protocol. All 51,760,560 training steps include 440,544 from 8,650 safety failures and 789,750 from 2,106 other timeouts. The three-class fit selected update 9,850 by validation cross-entropy (0.084883). Only the safety probability determines branch priority in the [target comparison](TARGET.md). Its guided reset arm keeps the original binary classifier.

## Paired diagnostic

Compare both scores on the [same held-out observations](causeDiagnostic53.json), independent of the validation set used to choose the checkpoint and thresholds. This catalog contains 20,480 episodes with action factor 0.9 and a 375-action limit. Of 305 failures, 249 were safety failures from 223 slots and 56 were pure timeouts.

| Metric for safety failures | Binary score | Safety score |
|---|---:|---:|
| AUC at reset | 0.7147 | 0.7080 |
| AUC at age 32 among episodes still running | 0.7378 | 0.7471 |
| AUC over all 1,301,860 pre-action steps | 0.7418 | 0.7495 |
| AUC over all steps with equal mass per episode | 0.7949 | 0.8036 |
| Safety failures among the 2,050 highest-scoring starts | 47 (2.29%) | 57 (2.78%) |
| Share of all 249 safety failures in that group | 18.88% | 22.89% |
| Other timeouts in that group | 17 | 9 |

The reset ranking selects the top tenth in each task, rounding to 410 of 4,096 and sharing ties at the cutoff. Its change in safety precision is +0.49 percentage points with a paired 95% interval of [−0.25, +1.22]. At ages 20, 32, 40 and 64, the task-average precision intervals also include zero. Repeated draws of the same initial slot stay together in each of 5,000 resamples. Each draw recalculates the top group. The pooled frame AUC puts more mass on long episodes. Equal-episode AUC weights each frame by the reciprocal of episode length and gives half credit to score ties.

### Last five actions

For each task, fix the 90th percentile on the separate validation catalog's positive-age observations. For each diagnostic failure, check whether any of its last five pre-action observations fell above that cutoff at an eligible time. The reset observation itself is ineligible. Average over all possible offsets between reset and inspection. Counts below are episodes times offsets. A higher cadence or score does not imply that a real lane would have been copied, or that the copy would have failed.

| Inspection interval | Eligible / total | Binary hits | Safety hits | Change in coverage, pp (95% interval) |
|---|---:|---:|---:|---:|
| 32 | 1,103 / 7,968 | 267 (3.35%) | 366 (4.59%) | +1.24 [+0.49, +2.05] |
| 8 | 1,103 / 1,992 | 267 (13.40%) | 366 (18.37%) | +4.97 [+1.94, +8.18] |
| 1 | 238 / 249 | 75 (30.12%) | 99 (39.76%) | +9.64 [+2.90, +16.54] |

High scores occupied 9.96% and 10.23% of eligible frames respectively. Timing intervals resample safety-failure slots with the two score sequences paired and thresholds held fixed. The labels, thresholds and cadence were chosen for diagnosis. Intervals omit model training variability. Earlier rolling-probe counts on the separate, uncapped adaptive stream used live within-task ranks and a different denominator.

## Equal temporal samples per episode

The [equal-episode fit](risk53000equal20.json) uses the same three labels, observations, seed and training episodes as the all-step safety fit. It draws 63 pre-action observations per episode per epoch, close to the original mean length of 63.18. Every episode of 63 or more steps supplies a uniform sample without replacement, including each 375-step timeout. Shorter episodes supply complete cycles of their observations and a random subset for the remainder. The subset is redrawn each epoch. Input normalization comes from the first draw. A complete epoch has 51,609,600 rows with 36,816,982 distinct episode-time pairs. The row counts for success, safety and timeout are 50,931,972, 544,950 and 132,678. The timeout fraction of failed rows falls from 64.19% to 19.58%.

The best checkpoint by cross-entropy on the unchanged all-step validation set was update 16,350 in epoch one. This is an early checkpoint within a shuffled epoch, so exactly 63 rows per episode applies to the sampling pool, not necessarily the prefix used by that checkpoint. The validation cross-entropy rose from 0.08488 to 0.09021. The two fits differ in their training prior and input moments. Better ranking on a subset need not improve probability calibration.

The [paired comparison](equalDiagnostic53.json) reuses the 20,480 diagnostic episodes above. Each comparison takes the safety output of the corresponding three-class model. The two columns differ only in model fitting, with each model using its own validation cutoff for the last-five diagnostic.

| Safety metric | All training steps | 63 per episode |
|---|---:|---:|
| AUC at reset | 0.7080 | 0.7933 |
| AUC at age 32 | 0.7471 | 0.7563 |
| AUC over all steps | 0.7495 | 0.7632 |
| AUC with equal mass per diagnostic episode | 0.8036 | 0.8711 |
| Safety failures among the highest 2,050 starts | 57 (2.78%) | 94 (4.59%) |
| Recall of the 249 safety failures at reset | 22.89% | 37.75% |
| Other timeouts among the highest 2,050 starts | 9 | 3 |

The change in safety precision at reset was +1.80 pp [95% interval +0.89, +2.75]. By task, safety hits changed from 18 to 29 for the gear, 9 to 22 for the 16 mm peg, 6 to 8 for the 12 mm peg, 11 to 11 for the rod and 13 to 24 for RJ45. At ages 20, 32, 40 and 64 the precision changes were +0.28, +0.33, −0.63 and +0.97 pp, with all four intervals including zero.

| Inspection interval | All-step hits | Equal-episode hits | Change in last-five safety coverage, pp (95% interval) |
|---|---:|---:|---:|
| 32 | 366 / 7,968 (4.59%) | 471 / 7,968 (5.91%) | +1.32 [+0.64, +2.03] |
| 8 | 366 / 1,992 (18.37%) | 471 / 1,992 (23.64%) | +5.27 [+2.55, +8.10] |
| 1 | 99 / 249 (39.76%) | 125 / 249 (50.20%) | +10.44 [+5.65, +15.54] |

These estimates concern scoring on fixed trajectories and do not measure actual copying, new failures collected, or policy improvement. The separate online comparison keeps the original all-step safety model fixed across both reduction arms.

## Reproduction

Use the pinned environment in [README.md](README.md). From the simulator directory, define `a` as the path to this code directory and `r` as the bulk rollout directory. The fits and diagnostic comparisons run on CPU. Destinations must be fresh. The binary prefix resolves both the source model and its original catalog manifest.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
./pyfast "$a/cause_risk.py" "$r/StableScale20" "$r/StableCause20"
./pyfast "$a/cause_diagnostic.py" "$r/StableScale20" "$r/StableCause20.pt" causeDiagnostic53.json
./pyfast "$a/cause_risk.py" "$r/StableScale20" "$r/StableEqual20" --equal-episodes
./pyfast "$a/cause_diagnostic.py" "$r/StableScale20" "$r/StableEqual20.pt" equalDiagnostic53.json "$r/StableCause20.pt"
```

Run `test_episode_draw.py`, `test_cause_risk.py` and `test_cause_diagnostic.py` for label precedence, cutoff ties, time alignment, weighted AUC and paired slot resampling.

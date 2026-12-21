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

## Reproduction

Use the pinned environment in [README.md](README.md). From the simulator directory, define `a` as the path to this code directory and `r` as the bulk rollout directory. The fits and diagnostic comparisons run on CPU. Destinations must be fresh. The binary prefix resolves both the source model and its original catalog manifest.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
./pyfast "$a/cause_risk.py" "$r/StableScale20" "$r/StableCause20"
./pyfast "$a/cause_diagnostic.py" "$r/StableScale20" "$r/StableCause20.pt" causeDiagnostic53.json
```

Run `test_cause_risk.py` and `test_cause_diagnostic.py` for label precedence, cutoff ties, time alignment, weighted AUC and paired slot resampling.

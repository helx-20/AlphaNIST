# Five-task comparison from model_53000

The baseline achieved 98.68% on validation8741. Treat the recent five-task average as a practical plateau. Further gains are possible.

The [balanced continuation and branch replay study](BALANCED.md) restores the upstream sampler on these five tasks and tests StableScale20 from the same 53,000 checkpoint.

## Frozen classifier

The checkpoint digest and three disjoint bank digests are in risk53000.json. Training, validation and diagnostics used 40,960, 20,480 and 20,480 episodes, with 604, 261 and 305 failures respectively. Collection used the evaluation action limit of 0.9 and a 15-second horizon. Validation cross-entropy selected update 600. Diagnostic AUC was 0.603 at reset, 0.699 at step 20, 0.728 at step 40 and 0.805 across all decisions. Later scores condition on episodes still active.

Under uniform starts versus a half-uniform, half-highest-decile mixture within task, estimated failures per 10,000 steps rose from 2.34 to 2.91. The paired slot bootstrap interval for the difference was +0.014 to +1.158. Large gear accounted for most of the estimated increase. RJ45 changed from 3.39 to 3.40. See reset_yield53000.json and slot_interval53000.json. Training uses an adaptive reset distribution, uncapped outputs and a different horizon, so this calculation cannot establish the effect on training.

## First training segment

Compare initial-only guided resets, mid-episode splitting only and ordinary continuation. Each receives the same policy and optimizer, seed 66, 4,096 environments and 2,000 updates of 32 steps (262,144,000 total). Each runs on one 4090. Use validation8741 after training with the usual action cap. Count raw failures per 10,000 training steps by task, pooled and excluding large gear. A single seed gives a descriptive comparison.

The split arm ranks active unit-weight lanes within task before each rollout after the first. For each highest-decile lane, keep one of a pair from the bottom fifth uniformly with weight 2 and replace the other with a copy of the high-risk lane. Each descendant gets weight 0.5. Reset restores unit weight and original lane friction. Only one such intervention is allowed per lineage. The prior rollout has already computed returns. Both experimental arms use step weights for systematic PPO minibatch resampling. Adaptive reset statistics and normalization still see the changed population. Weight conservation does not guarantee unbiased training.

The same-action probe copied 250 pairs across five tasks. Maximum immediate state discrepancy was 1.91e-6, with identical friction arrays and successful material restoration. No first-step termination disagreed. Eight pairs had different termination timing over five steps on the final probe. Treat the simulator copy as approximate. A 36-update smoke run verified model_53036 after all contributing episodes closed without solver faults.

Run window_report.py --stable with guided, split and optionally ordinary logs in order.

## Training counts at 55,000

Each arm ran 262,144,000 environment steps from the frozen start, with zero solver faults. All three final checkpoints passed verification. The split arm performed 514,281 split operations. The table reports unweighted failure terminations per 10,000 actual steps, including timeouts and safety terminations. See windowsStableA.json for counts and 100-update windows.

| Task | Ordinary | Initial resampling | Mid-episode split |
|---|---:|---:|---:|
| Large gear | 10.657 | 6.832 | 11.556 |
| 16 mm peg | 3.769 | 2.871 | 3.290 |
| 12 mm peg | 2.877 | 2.581 | 2.763 |
| 8 mm rod | 3.982 | 2.888 | 6.251 |
| RJ45 | 5.578 | 4.711 | 5.525 |
| Excluding large gear | 4.699 | 3.939 | 4.893 |
| All | 5.129 | 4.122 | 5.303 |

Ordinary continuation used the adaptive reset sampler with the same task priorities. Relative to its 134,458 failures, splitting added 4,563 (+3.39%) and initial resampling lost 26,391 (−19.63%). Excluding gear the corresponding changes per 10,000 steps were +4.14% and −16.16%. The ordinary PPO generator visits every step five times, implying 672,290 failure-terminal appearances.

The split arm recorded 139,021 failures versus 108,067 (+28.6%). It recorded more in all 20 consecutive windows. These windows share a training history and descendants can share a prefix. PPO used 654,650 versus 614,455 failure-terminal appearances across five epochs after resampling (+6.5%). The two counts measure different things. The training catalog score summaries differed at startup even with the same seed. Support masks are local to each run.

## Paired validation

On the same 20,480 validation episodes, success was 98.68% at the start, 97.61% after initial resampling and 98.27% after splitting. Split minus initial was +0.66 percentage points [0.38, 0.94]. Split minus start was −0.41 [−0.65, −0.17] and initial minus start was −1.07 [−1.34, −0.80]. Intervals resample matched slots within task. They do not cover training randomness or hardware variation. Initial resampling was evaluated on a 4090 and splitting on a 3090. See validationStableA.json.

Pooled relative step ESS was 63.5% for initial resampling and 83.4% for splitting. This measures weight concentration before PPO draws and ignores dependence between steps or related branches.

## Training size follow-up

Freeze the 53,000 policy. Add nine independent training catalogs with 16 batches of 2,560 each, with starting seeds 411000 through 419000 in increments of 1000. The original training bank and the first four new banks target 204,800 episodes. All ten target 409,600 before solver-fault exclusions. Keep both held-out banks fixed. Each catalog samples slots with replacement within task. Repeated steps and repeated starts are dependent.

For each scale use PREFIX-train, PREFIX-valid and PREFIX-diag symlinks to the original StableA folders. Run expand_risk.py PREFIX MODEL StableX1-train ... with extra directory names relative to the prefix parent. The fit checks exact state overlap between catalogs, disjoint random streams and policy digests. As in the original fit, select by validation cross-entropy, then report held-out results using reset_yield.py and slot_interval.py on PREFIX. Reusing these diagnostics supports a learning curve, not a new untouched test.

## Ordinary continuation comparison

| Policy | Successes / 20,480 | Macro success | Difference vs ordinary in percentage points (95% paired slot interval) |
|---|---:|---:|---:|
| Frozen start | 20,209 | 98.68% | +0.62 [0.37, 0.88] |
| Ordinary | 20,082 | 98.06% | Reference |
| Initial resampling | 19,990 | 97.61% | −0.45 [−0.74, −0.16] |
| Mid-episode split | 20,125 | 98.27% | +0.21 [−0.05, 0.47] |

All three continuations finished below the frozen start. Retain model_53000. Splitting produced 43 more successes than ordinary continuation on the same validation slots, with an interval spanning zero. Both ran validation on a 3090. All four evaluations had zero solver exclusions. Training used the original 40,960-episode classifier where needed. No result here measures the effect of a larger classifier. Run stable_report.py VALIDATION_DIR guided split control from the directory containing stable.path and the three training logs to regenerate the combined audit.

## Learning curve results

| Training episodes | Failures | Best update | Validation CE | Reset AUC | Step 20 AUC | Step 40 AUC | All-step AUC | Projected failures per 10k |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40,960 | 604 | 600 | 0.09870 | 0.603 | 0.699 | 0.728 | 0.805 | 2.911 |
| 204,800 | 2,636 | 1,750 | 0.08809 | 0.656 | 0.722 | 0.771 | 0.845 | 3.500 |
| 409,600 | 5,372 | 3,450 | 0.07934 | 0.667 | 0.776 | 0.783 | 0.863 | 3.504 |

The largest training set contains 25,875,812 decision steps, with no solver exclusions. The best validation loss occurred within the first epoch at every scale. See curve53.json for the epoch curves and paired slot intervals. The comparison uses the same 20,480 diagnostic episodes at all sizes. These intervals exclude classifier seed and training bank variation.

Doubling from 204,800 to 409,600 improved all-step ranking, but changed the projected reset yield by just +0.004 [−0.784, +0.668] per 10,000 steps. Excluding gear, the corresponding change was +0.290 [−0.573, +0.944]. RJ45 reset AUC moved from 0.561 to 0.556. Its projected yield rose from 3.52 to 3.83 with a paired difference of +0.30 [−0.83, +1.34]. The projection mixes uniform sampling and the highest decile equally within task. It cannot establish gains over adaptive training or measure the effect of mid-episode splits.

## Ordinary continuation at matched simulation cost

Both runs loaded model_53000 and its optimizer with the same initial learning rate (0.000050625), then restarted the reset statistics. Each used 262,144,000 steps, five PPO epochs and four minibatches per epoch. Neither recorded a solver fault.

| GPUs | Steps per rollout | Rollouts | Optimizer steps | Completed episodes | Failures | Failures per 10k steps |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 131,072 | 2,000 | 40,000 | 3,317,543 | 134,458 | 5.129 |
| 2 | 262,144 | 1,000 | 20,000 | 3,249,152 | 128,458 | 4.900 |

The dual run adds a second training seed and reset bank, doubles the global minibatch size and halves the number of optimizer steps. This comparison cannot isolate any one of these changes. Run `dual_report.py VALIDATION_DIR` alongside stable.path, controlStableA.log and dualStableA.log to reproduce dualCheck53.json.

On validation bank 8741 (15 s, action cap 0.9, 3090, 4,096 episodes per task, zero exclusions), the dual run did not reproduce the single run's loss.

| Model | Successes / 20,480 | Five-task mean | Change from start in pp (95% paired interval) | Contact force flags | RJ45 contact force flags |
|---|---:|---:|---:|---:|---:|
| Start 53,000 | 20,209 | 98.68% | — | 198 | 91 |
| Single 55,000 | 20,082 | 98.06% | −0.62 [−0.88, −0.37] | 326 | 150 |
| Dual 54,000 | 20,225 | 98.75% | +0.08 [−0.14, +0.29] | 199 | 85 |

Dual gained 143 successes over single (+0.70 pp [0.44, 0.95]), including 70 on RJ45. Contact flags can overlap other outcomes. The paired slot intervals measure evaluation uncertainty for these checkpoints and exclude training variation. Use dual continuation as the matched reference for future dual runs.

## Dual GPU comparison with 409,600 classifier training episodes

Each continuation starts from model_53000 with its optimizer, fresh adaptive statistics, seeds 66/67, the official binary reward and uncapped actions. Each runs 1,000 updates on two 4090s (262,144,000 simulator steps). The guided reset and mid-episode split runs both use StableScale10 (47576493). The ordinary run only logged scores from the original classifier, so its high-score pool has different membership. The classifier data collection and fitting costs are separate from these PPO budgets.

| Method | Completed episodes | Raw failures | Failures per 10k steps | Failure terminal appearances over five PPO epochs |
|---|---:|---:|---:|---:|
| Ordinary | 3,249,152 | 128,458 | 4.900 | 642,290 |
| Guided reset | 3,446,676 | 97,659 | 3.725 | 547,335 |
| Mid-episode split | 2,763,159 | 128,729 | 4.911 | 595,895 |

All three finished without solver faults. The two ranks produced 258,540 and 259,387 splits. Splitting gained only 271 failures (+0.21%) over ordinary continuation. Gear contributed 9,234 fewer failures and the other four tasks together contributed 9,505 more. Excluding gear, the pooled rate rose from 4.074 to 4.447 per 10k steps. The last column counts repeated uses of terminal steps after minibatch sampling. It does not measure gradient contribution.

Guided reset collected 24.0% fewer failures. Within that run the top-decile pool produced fewer failures per step than its complement in all ten 100-update windows (4.36 vs 5.65 per 10k in the first and 3.22 vs 5.40 in the last). The adaptive sampler could also draw from the top decile, and policy updates occurred within each window. These numbers cannot identify which proposal generated a failure or establish frozen-policy ranking quality.

### Fixed-bank evaluation

Bank 8741, 15 seconds, cap 0.9, stochastic actions, eight matched batches, 4,096 episodes per task. All checkpoints had matching initial observation digests, slot assignments and evaluation seeds, with zero exclusions.

| Method | Successes / 20,480 | Five-task mean | Difference vs ordinary in pp (95% paired interval) |
|---|---:|---:|---:|
| Frozen start | 20,209 | 98.68% | −0.08 [−0.29, +0.14] |
| Ordinary | 20,225 | 98.75% | — |
| Guided reset | 20,105 | 98.17% | −0.59 [−0.84, −0.33] |
| Mid-episode split | 20,172 | 98.50% | −0.26 [−0.48, −0.03] |

Splitting gained 67 successes over guided reset (+0.33 pp [0.08, 0.59]) but lost 53 relative to ordinary continuation, including 48 additional contact force flags. Its difference from the frozen start was −0.18 pp [−0.40, +0.04]. Neither method improved on ordinary continuation in this run. Intervals use 5,000 paired bootstrap draws of unique initial slots within each task, keeping repeated observations together. Each arm has one training trajectory, so these intervals do not cover training variability.

Run `dual_scale.py VALIDATION_DIR` beside stable.path and the three dual training logs to reproduce [dualScale.json](dualScale.json).

## Scaling from 409,600 to 819,200 episodes

Doubling the data improved reset ranking, but did not reliably put more failures in the highest-scoring decile. The frozen 53,000 policy generated ten additional independent training banks on two 4090s (X11–20). The partial X10 bank was excluded. The combined 20 banks contain 819,200 episodes, 10,756 failures and 51,760,560 steps with zero solver exclusions. The validation and diagnostic banks stayed fixed. Each model used one training seed (731).

| Training episodes | Best update | Validation CE | Reset AUC | All-step AUC | Projected reset failures per 10k |
|---|---:|---:|---:|---:|---:|
| 409,600 | 3,450 | 0.07934 | 0.667 | 0.863 | 3.504 |
| 819,200 | 9,300 | 0.07519 | 0.728 | 0.869 | 3.444 |

The reset projection mixes uniform and top-decile sampling equally within task. Its paired change was −0.061 [−0.562, +0.687] failures per 10,000 steps. Excluding gear, the change was +0.009 [−0.484, +0.781]. RJ45 reset AUC rose from 0.556 to 0.598.

### Eventual failure among the highest-scoring 10%

The shared diagnostic set has 305 failures in 20,480 episodes. At each pre-action age, rank the remaining episodes within each task, split cutoff ties fractionally and average the five selected failure rates equally. AUC pools tasks. Differences are new minus old in percentage points, with 95% paired intervals from 5,000 within-task initial-slot bootstrap draws, reselecting each decile. These intervals omit training variation.

| Age | AUC old → new | Selected failure rate old → new | Difference in pp |
|---:|---:|---:|---:|
| 0 | 0.667 → 0.728 | 3.17% → 3.12% | −0.05 [−0.71, +1.01] |
| 20 | 0.776 → 0.766 | 3.73% → 3.56% | −0.17 [−0.66, +0.62] |
| 32 | 0.786 → 0.775 | 4.03% → 4.47% | +0.45 [−0.41, +1.22] |
| 40 | 0.783 → 0.804 | 5.15% → 5.01% | −0.14 [−0.89, +0.58] |
| 64 | 0.804 → 0.824 | 7.25% → 7.41% | +0.17 [−0.39, +0.75] |

All five intervals include zero. Live splitting selects eligible states of mixed ages at rollout boundaries during policy updates. These fixed-age diagnostics cannot establish its failure yield or policy improvement. See [fit summary](risk53000x20.json), [four-scale curve](curve53x20.json) and [decile comparisons](tail53x20.json). Reproduce the last table with `risk_tail.py OLD_PREFIX NEW_PREFIX OUTPUT_JSON`.

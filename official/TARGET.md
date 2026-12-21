# Matching the evaluation start distribution

## Target and proposal

The five-task validation used here gives each task probability 0.2, then draws an initial slot uniformly with replacement from that task in a held-out mixed catalog. The seven reset labels occur in their catalog proportions within each task. The upstream play preset uses only random starts. These results refer to the mixed benchmark.

On each training worker, let N_t be the number of slots for task t in its own catalog. The target for slot i of that task is p(i) = 0.2/N_t. The training catalogs are independent of the evaluation and classifier catalogs. Each worker reuses its exact catalog and initial material arrays across runs. When a proposal is needed its scores are frozen before training. Reusing the sampling law leaves the validation slots held out.

| Arm | Proposal at reset | Subsequent resampling | Step weight |
|---|---|---|---|
| Ordinary | p | None | 1 |
| Recursive | p | [Branch or retain low states](TREE.md) every 32 actions | Inherit the current weight and divide by the number of children. The survivor of a fair low pair gets 2. |
| Guided reset | q | None | p(i)/q(i) for the entire episode |

The guided arm uses a frozen binary classifier trained on 819,200 episodes. It labels all states of failed episodes as positive. Its top tenth within task defines h_t, normalized to sum to one in that task. Ties at the cutoff split the remaining probability mass. For guided resets, q(i) = 0.5p(i) + 0.1h_t(i). Both distributions have mass 0.2 in each task. The largest reset weight is 2. Neither resampling rule selects candidate actions.

The recursive arm uses the safety probability from a [three-class classifier](CAUSES.md). Labels describe the terminal outcome of the whole episode. Abnormal termination, excessive contact or leaving the workspace take priority over success. Unsuccessful time limits without those flags form a separate class. Only the safety probability ranks the active states. The original binary probe is still used to verify the common catalog and record the guided-reset proposal.

A private random stream generates draws in reset order, sorting the cumulative distribution by task. The same draw index has the same task across arms. Ordinary and recursive runs share the slot sequence as well. Their trajectories and total numbers of starts can differ. The reset monitor still receives outcomes, but explicit slot requests override its adaptive draw. All arms replace the first batch before training and start the episode clocks at zero.

## Frozen check

Freeze the policy at update 53,000, use a 15-second limit and action factor 0.9, and run 2,560 lanes. Each arm enrolls the first 8,192 new starts **per task** on a common independent diagnostic catalog. Enrollment depends on draw order, including any start that is later discarded. Keep simulating for a full 375 actions after the final enrolled reset. Additional starts fill lanes but do not enter this cohort. This design avoids selecting only short or finished episodes at the cutoff.

For root i let F_i = Σ w_ij × failure_ij and M_i = Σ w_ij over terminal descendants j. A discarded root contributes zero to both. Ordinary and fully followed high-score roots have unit mass. For a pair of low roots, one receives zero and one receives two with equal probability. In guided resets each root receives its reset weight. Every terminal is linked back to the original ticket, slot and expected total weight. A solver fault invalidates the diagnostic.

The main estimate is Σ F_i / 40,960. Also report Σ F_i / Σ M_i, the unweighted fraction of failed leaves, and the effective sample size from the weights. The first denominator is fixed. The second estimator normalizes the realized weight total. Each importance or branching correction preserves the conditional first moment under valid draws and faithful continuation, assuming the same transition law after copying. Cross-lane state restoration, interaction among concurrent trajectories and finite samples can affect these checks.

Approximate ranges for changes in failure rate pair draw indices within task, sum both contributions of a roulette pair when present, and combine task standard errors with equal weight. They are descriptive. Repeated slots, shared simulation dynamics, adaptive ranking and training randomness are outside this calculation. In the guided arm a given draw index can map to a different slot.

### Fixed-start results

The [frozen audit](calibration53.json) follows 40,960 original starts in each arm. Each arm uses a different number of simulator steps to finish all follow-up, so these counts measure outcomes per enrolled start. Only the training runs below use equal step budgets.

| Arm | Raw failed terminals | Safety / timeout | Failed starts | Failing slots | Weighted failures / 40,960 | Difference from ordinary, pp (approx. 95% range) |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 542 | 403 / 139 | 542 | 396 | 1.323% | — |
| Safety-based recursion | 1,098 | 706 / 392 | 691 | 497 | 1.397% | +0.073 [−0.082, +0.229] |
| Guided reset | 855 | 643 / 212 | 855 | 415 | 1.471% | +0.148 [−0.039, +0.335] |

On the recursive arm 12,006 enrolled starts were discarded and 11,987 were retained at double weight. A roulette pair can straddle the enrollment boundary. Every terminal matched its assigned initial slot. The measured terminal mass per enrolled start was 1.0000, 0.9995 and 0.9939 for ordinary, recursive and guided respectively. With the realized mass as denominator, the corresponding failure estimates were 1.323%, 1.397% and 1.480%. Agreement of the weight ledger and overlap with zero in the overall differences cannot establish equivalence.

The original high-score group comprised 4,028 of 40,960 ordinary starts and contained 109 of 542 failures, including 81 of 403 safety failures. Guided sampling raised its frequency to 55.33%. Its weighted contribution per start was 10.06%. The ordinary, recursive and guided failure-only effective sample sizes were 542, 444 and 362 by terminal, 542, 427 and 362 by original start, and 255, 246 and 202 by initial slot.

For safety failures alone, the estimated change from ordinary was +0.098 pp [−0.037, +0.233] with recursion and +0.207 pp [+0.039, +0.375] with guided resets. This last comparison is exploratory. The high group's weighted safety counts were 81 and 79.75 for ordinary and guided, while the remaining group contributed 322 and 408. This motivates an independent change of draw and action seeds while retaining the proposal. The intervals above do not correct for examining several outcomes.

### Second stream and a less aggressive reset proposal

The [second stream](calibrationRepeat53.json) uses the same slots, proposal and frozen policy with fresh reset and action seeds (+100,000). We ran the second comparison on a 4090, including its own ordinary control. Each arm again enrolls 40,960 starts. The ordinary arm collected 592 failures (473 safety, 119 timeout). Binary guided resets collected 828 (613 safety, 215 timeout). The estimated failure rates after weighting were 1.445% and 1.437%, a difference of −0.008 pp [−0.196, +0.180]. The safety difference was −0.017 pp [−0.186, +0.152], and the timeout difference was +0.009 pp [−0.075, +0.093]. The first stream's higher weighted safety rate with guided resets did not replicate. A small bias in either direction remains possible.

The [reset projection](resetProjection53.json) uses **only ordinary starts** from each stream. Lock the top 819 slots across the five tasks before examining the outcomes. For the safety outcome Y and duration L, let a = q/p and C = E_p[aL] / E_p[L]. The projected raw safety yield per step relative to ordinary is E_p[a | Y=1] / C. For an independent fixed-count estimate at matched expected simulator cost, the variance ratio is C × (E_p[1/a | Y=1] − μ) / (1 − μ), where μ = E_p[Y]. These projections exclude subsequent branching, shared trajectories, PPO gradients and policy drift.

| Safety score | Stream | High-group safety hits | Proposed high share | Relative raw safety / step | Approximate fixed-cost variance ratio |
|---|---|---:|---:|---:|---:|
| All steps | First | 81 / 403 | 20% | 1.095 | 1.016 |
| All steps | Second | 91 / 473 | 20% | 1.091 | 1.016 |
| Equal episodes | First | 162 / 403 | 20% | 1.299 | 0.898 |
| Equal episodes | Second | 176 / 473 | 20% | 1.268 | 0.916 |
| Equal episodes | First | 162 / 403 | 55% | 2.224 | 1.436 |
| Equal episodes | Second | 176 / 473 | 55% | 2.103 | 1.491 |

The selected equal-episode classifier covered 40.2% and 37.2% of safety failures. With 20% of starts allocated to the high group, the projection favors safety yield and variance in both streams. Assigning 55% to this group sacrifices variance for additional raw failures. This supports testing 20% in the combined experiment.

## Training and validation

Each arm continues the same model and optimizer at update 53,000. Use two 4090 workers, seeds 66 and 67, 4,096 lanes per worker, 1,000 updates and 32 actions per update. The primary collection comparison counts raw failure terminals in exactly 262,144,000 training steps before PPO resampling. Count distinct failing slots separately from failed descendant trajectories and unique terminal transitions used by PPO. The same slot can generate many unrelated episodes.

Training retains the upstream binary reward, uncapped actions and 350-step limit. Evaluation uses the mixed validation8741 bank, eight matched batches, 4,096 trials per task, action factor 0.9 and 375 steps. Safety failures override success. The paired 95% intervals resample validation slots within task and omit between-run training variability.

The correction targets the reset law and the conditional resampling events. In the draw arms PPO reuses a weight-normalized draw per rank after advantage computation. The [coverage comparison](COVERAGE.md) also includes an arm that uses every row and weights the loss. Observation normalization, time spent in long episodes, PPO clipping, policy changes and finite-batch normalization can all affect the learned policy. Matching starts alone cannot establish an unbiased policy gradient for a capped, 15-second success objective.

### Failure weight concentration

For each cause, retain the mass w of every failed terminal. Report (Σ w)² / Σ w² before stochastic PPO draws. Recompute after first summing the masses within each original reset, then within each initial slot on each worker. Slots with the same number on separate workers are distinct. The three values measure concentration under different groupings. They do not capture shared dynamics, gradient direction or the full variance of a policy update. Segment records now include their slot after copying, checked against the independent raw slot counts. Older branch records lack those IDs and give no weighted slot statistic.

### Matched 1,000-update results

**The recursive run ended 91 successes below ordinary on 20,480 matched trials.** This included 80 more safety failures and 11 more timeouts. RJ45 accounted for 49 of the missing successes. The interval for the five-task mean change excludes zero under resampling of validation slots. It leaves variation across training runs unmeasured.

The [verified comparison](target20.json) uses one continuation per arm and the same initial model, optimizer and training slots. Ordinary drew uniform starts. The recursive arm kept this start law, inspected every 32 actions and used the all-step safety model. A separate reset-only continuation was replaced by the [combined experiment](JOINT.md). The reset-only arm appears in the frozen study and short integration check.

| Model | Large gear % | 16 mm peg % | 12 mm peg % | 8 mm rod % | RJ45 % | Mean | Safety | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Start at 53,000 | 98.78 | 99.05 | 99.39 | 99.39 | 96.78 | 98.677% | 206 | 65 |
| Ordinary | 98.14 | 99.07 | 99.49 | 99.37 | 96.88 | 98.589% | 247 | 42 |
| Recursive, draw | 97.78 | 98.97 | 99.00 | 99.29 | 95.68 | 98.145% | 327 | 53 |

Clean successes out of 20,480 were 20,209 at the start, 20,191 after ordinary training and 20,100 after recursive training. Changes against the start were −0.088 [−0.307, +0.134] and −0.532 [−0.766, −0.291] percentage points respectively. No solver-fault episode was excluded. The matched differences below use 5,000 bootstrap replicates by validation slot within task. Positive changes in a failure category mean more failures.

| Versus ordinary | Gained successes | Lost successes | Change in success, pp | Change in safety failures, pp | Change in timeouts, pp |
|---|---:|---:|---:|---:|---:|
| Recursive, draw | 246 | 337 | −0.444 [−0.676, −0.214] | +0.391 [+0.177, +0.606] | +0.054 [−0.034, +0.140] |

### More collected failures, fewer distinct failures in PPO

| Arm | Completed | Failures | Safety | Timeout | Failures per 10k steps | Ratio | Failed resets | Failing slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 4,363,884 | 77,404 | 67,669 | 9,735 | 2.953 | 1.000× | 77,404 | 11,453 |
| Recursive, draw | 3,531,360 | 129,616 | 89,066 | 40,550 | 4.944 | 1.675× | 85,475 | 10,876 |

Of 52,212 extra failure terminals, 21,397 were safety failures and 30,815 were timeouts. Merging failed descendants of one reset leaves 8,071 extra failed resets. The number of distinct failing slots fell by 577. The raw count rose in every task.

| Failed terminals / safety subset | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|
| Ordinary | 12,841 / 12,661 | 10,110 / 9,008 | 9,215 / 8,262 | 9,431 / 8,023 | 35,807 / 29,715 |
| Recursive, draw | 17,203 / 15,946 | 17,172 / 11,735 | 15,926 / 10,400 | 15,630 / 10,288 | 63,685 / 40,697 |

| Arm | Collected failures | Used failures | Resets used | Slots used | Used safety | Safety resets used | Safety slots used |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 77,404 | 77,404 | 77,404 | 11,453 | 67,669 | 67,669 | 11,344 |
| Recursive, draw | 129,616 | 60,528 | 58,776 | 10,671 | 53,086 | 52,222 | 10,543 |

The recursive draw selected 88,800 failed-terminal occurrences per pass. Of these, 28,272 were repeated selections. It omitted 69,088 of the 129,616 distinct failed terminals in **all five passes**. The 60,528 that entered PPO represent 21.8% fewer distinct failures than ordinary. Among safety slots reaching PPO, 966 had no safety failure in the ordinary arm while 1,767 ordinary safety slots were absent. Safety terminals after action five of their original episode also fell, from 58,598 to 44,850. These are counts of transitions. They cannot establish how much information a policy update gained.

### Concentration before and after drawing

The pre-draw failure counts below use the sampling weights described above. Across **all** steps the relative effective count was 100% for ordinary and 61.95% for recursive training. Weighted failures divided by weighted simulator steps give 2.953 and 3.385 per ten thousand respectively. This rate changes with the experienced trajectories and the time spent on them.

| Sampling weights | Failure terminals | Resets | Slots | Safety terminals | Safety resets | Safety slots |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 77,404 | 77,404 | 2,722 | 67,669 | 67,669 | 2,800 |
| Recursive, draw | 56,462 | 54,870 | 2,961 | 49,050 | 48,274 | 3,044 |

For [one PPO pass](COVERAGE.md), here are the sum of coefficients and effective counts rounded to the nearest integer. The last row applies full weighting to this same collection only. The model above was trained with the draw.

| Coefficients | Failure mass | Terminals | Resets | Slots | Safety mass | Safety terminals | Safety resets | Safety slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 77,404 | 77,404 | 77,404 | 2,722 | 67,669 | 67,669 | 67,669 | 2,800 |
| Recursive, actual draw | 88,800 | 49,774 | 48,526 | 2,958 | 77,259 | 43,781 | 43,160 | 3,039 |
| Recursive, unused full loss | 88,754 | 56,462 | 54,868 | 2,963 | 77,160 | 49,045 | 48,269 | 3,046 |

## Short integration check

The three [36-update runs](targetSmoke.json) used the original binary score for both branching and guided resets, with independent seeds 966/967 and 9,437,184 simulator steps each. No solver fault occurred. The two rank catalogs and material digests matched across arms. The ordinary and recursive runs also had identical initial observation digests. The guided proposal chose high-scoring slots on 54.95% of resets. Correcting by p/q returned the high group to 9.99% of the weighted reset mass, with relative reset effective sample size 55.04%. This check concerns only the start weights.

| Method | Completions | Raw failures | Safety | Other timeouts | Failed roots | Distinct failing slots |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 148,089 | 2,549 | 2,222 | 327 | 2,549 | 1,833 |
| Recursive | 114,431 | 5,270 | 2,325 | 2,945 | 2,509 | 1,749 |
| Guided reset | 141,523 | 3,383 | 2,879 | 504 | 3,383 | 1,578 |

Recursive branching produced 31,850 copies across 20,706 events. Of these events 10,301 were further splits. Raw failure yield was 2.07× ordinary, with 2,618 of the 2,721 additional failures attributable to the timeout category. Among all failures, counting each start only once removed 2,761 entries. Those consisted of 2,299 repeated timeouts, 342 repeated safety failures and 120 cases with both categories on the same root. Of 1,209 branching roots with a failed leaf, 1,087 also had at least one successful descendant. Thus shared roots can carry different terminal outcomes.

The failure-only effective sample sizes by terminal were 2,549, 1,794.7 and 1,452.5. Merging repeated failures by reset reduced the recursive value to 1,690.2. Only the later safety-score runs have the branch slot IDs needed for exact slot-level weight sums.

Run `target_smoke.py TRAINING_DIR` next to the three logs with the prefix `smokeTarget`. The integration check tests instrumentation and weight accounting. It covers fewer than four maximum episode lengths per lane and has no paired final-policy evaluation.

## Reproduction

Use the pinned setup in [README.md](README.md) and the dual launch dimensions in [BALANCED.md](BALANCED.md). Leave `NIST_RJ40` unset. Set `NIST_REWARD=five-official`, `NIST_CAP=0`, `NIST_CONTINUE` to the verified model at 53,000 and `NIST_RISK_PREFIX` to StableScale20 without its extension. Set `NIST_TARGET_DIR` to a fresh directory under the bulk `target20` folder. Use the same directory for ordinary and recursive training. Run `NIST_RISK_MODE=control` first to write each rank's catalog. Then run `tree` with `NIST_BRANCH_CAUSE` pointing to StableCause20.pt and the audit prefix in [TREE.md](TREE.md). For the separate binary integration check, omit `NIST_BRANCH_CAUSE` for the seed-966 tree and unset both the branch model and audit prefix for `guided`. Use separate seed-966 smoke and seed-66 production directories. Training logs are named `TargetControlStableA.log` and `TargetTreeStableA.log`. Evaluation keys use the corresponding stem followed by `-54000`. Run `target_report.py VALIDATION_DIR TRAINING_DIR control tree` alongside stable.path and the logs.

For the frozen diagnostic, use the adaptive replay panel only to restore the independent catalog and verify materials. Set `FORK_TARGET_REFERENCE` to that panel, `FORK_ROLLING=1`, `NIST_CAP=0.9`, and a new directory ending in `balanced20/calibration53`. Keep the reference's seed and collection metadata. Set `NIST_BRANCH_CAUSE` to the same classifier path as the production tree. To start ordinary and guided while the new classifier fits, run with `FORK_TARGET_BASE=1` and no branch model, then unset that flag and resume in the same directory with the branch model. The resumed run verifies the saved configurations and reuses those two cohorts. Run `fork_probe.py` followed by `target_calibration_report.py OUTPUT_DIR`. To reproduce the second ordinary and guided streams, use a new `balanced20/calibrationRepeat53` directory, `FORK_TARGET_BASE=1` and no branch model. The script retrieves the original proposal and applies the seed offset. After both streams and the [live ranks](CAUSES.md) finish, run `reset_projection.py BALANCED20`. The CPU tests are `test_target_reset.py`, `test_target_calibration.py` and `test_reset_projection.py`.

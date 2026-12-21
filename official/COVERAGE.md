# Which transitions reach PPO?

The policy is updated online. After each worker collects 32 steps on 4,096 lanes, it computes returns and generalized advantage estimates (GAE). The two workers together provide 262,144 transitions. PPO then makes five passes with four minibatches per pass before the next collection. There is no replay buffer across updates. The [criticality model](CAUSES.md) is fitted offline and held fixed throughout.

The comparison fixes [recursive sampling](TREE.md), its safety classifier, the rollout size and the optimizer budget. Each worker computes a separate normalization over its entire rollout. With n transitions and positive terminal or intermediate sampling weights w, write aᵢ = n wᵢ / Σⱼ wⱼ. The sum of a over each worker's rollout is n.

| Reduction | Which rows appear per pass | Contribution within a minibatch |
|---|---|---|
| Systematic draw | One randomized systematic draw with expected multiplicity aᵢ. Reuse that index list in all five passes. | Uniform mean over drawn rows, including repeats |
| Full weighted loss | Each row exactly once, in one shuffled order reused for all five passes | Mean of aᵢ times the corresponding individual loss |

The full version multiplies the **clipped** policy and value losses, entropy and the KL statistic used by the learning-rate controller. It uses the rollout denominator throughout and keeps the sampler's full weight range. Both arms compute advantages and observation normalization on the original collected rollout using the pinned runner's defaults. Both arms use the same rule for updating the statistics. Their numeric values depend on the observed rollouts. Under fixed inputs and parameters the mean loss over a full pass matches the expectation of systematic draws. Adaptive learning rates, stochastic minibatches, gradient clipping, optimizer state and subsequent policy rollouts can all differ. This comparison cannot guarantee an unbiased policy gradient or an improvement in validation success.

The [1,000-update comparison](JOINT.md#held-out-results) and its [per-pass audit](JOINT_RESULTS.md) use the combined reset proposal and an eight-action inspection interval. The short check below uses the earlier 32-action design.

## Auditing coverage

Both arms generate a permutation and the same kind of systematic draw. In the full-loss arm only the permutation feeds the optimizer. Recording the unused draw shows exactly which transitions that draw would have omitted **on those same collected batches**. The unused draw has its own offset generator. The full-loss arm has no omitted transitions. In the draw arm the logged multiplicity is the actual multiplicity for each pass.

Coverage counts separate failed terminal transitions, different resets that led to a failure, and initial slots. Each reset has a unique worker, tick and lane identity. Each descendant inherits that identity when copied. The same initial slot can be drawn many times. The audit checks the per-slot and per-cause totals against the independent training ledger, matches total masses and root counts to the split forest, and verifies that logged optimizer appearances agree with the selected reduction. Counting only terminal transitions is a diagnostic. Earlier steps can also receive a learning signal through GAE, and a sampled step can have a small or clipped gradient.

The CPU test compares a full update with all weights equal to one against the installed PPO implementation. It checks losses, model and optimizer states, normalization inputs and random state. A separate calculation explicitly replicates six weight levels in integer proportions and compares losses and gradients. In a synthetic draw with missing terminals the coverage test also rejects a broken lineage.

### Storage at a split

The [first-transition test](test_branch_transition.py) installs the training hooks and runs the real copy routine and pinned PPO storage on 500 synthetic CPU lanes. Physics, policy networks and distributed communication are replaced with test doubles. Each reduction creates 100, 40, 35 and 20 copies at actions 8, 16, 24 and 32. Of the 195 copies, 95 come from previously split sources.

Before copying inside a rollout, the displaced lane’s final transition receives γ times the value of its **own** last observation, then closes for the advantage calculation. The [return test](test_branch_bootstrap.py) checks that changing the replacement trajectory leaves prior returns intact. At action 32, the completed rollout has already bootstrapped the last observation. On the next decision, the copy starts with the source observation and samples its own action. The test checks the policy, perception and critic inputs, action, Gaussian parameters, log probability and value that reach storage. It does not assess simulator state fidelity.

### Weight concentration after selecting the rows

The sampling weights in [TARGET.md](TARGET.md) describe collection. The separate `coverage.coefficients.per_epoch` table reconstructs what one PPO pass uses. For a draw, the coefficient of a terminal is its multiplicity in the fixed index list, including zero for an omission. For full loss it is aᵢ cast to float32 as in the minibatch. Ordinary uses 1. For each recorded rollout the report calculates both reductions and names the active one in `actual`. Using another reduction on the same data describes its coverage for that batch. It cannot predict the subsequent behavior of a retrained policy.

For each cause compute (Σ c)² / Σ c² across terminal coefficients c. Also sum c within each original reset or initial slot **before squaring**. Multiplying every coefficient by five for repeated passes leaves each ratio unchanged. These counts describe how concentrated loss coefficients are. They ignore individual loss magnitudes, clipping and gradient covariance. The counts give no guarantee of independent information.

Support changes compare slots where at least one failed terminal of the given type reaches PPO with the ordinary arm at equal steps. A newly covered slot can be known to both arms from successful trajectories. Each comparison distinguishes added and lost slots, and records distinct terminals on each side. Early failures are within actions 1–5 of the **original reset**. A later safety failure can come from the same reset on a different descendant. Cause and age counts add at the terminal level only.

### Initial scores and terminal weights

The [combined audit](JOINT.md) partitions the common catalog using each worker's frozen **safety** proposal, including any ties with positive proposal mass. Apply that same partition to ordinary failure counts. `safety_support` records the raw and weighted step budgets, starts, distinct failures reaching the learner, roots, slots and per-pass coefficients. A split can increase the number of terminations credited to a high-scoring slot while removing a different trajectory before it reaches a terminal state. This is why the proportion of steps spent on high-scoring starts can differ markedly from their proportion of resets.

`safety_by_task` repeats the partition within each of the five tasks. The report reconciles every subtotal with the original counts and independently checks the per-task steps and completions against the training log.

`safety_by_lineage` then groups safety failures by the branch multiplier before multiplying by the reset ratio. Split descendants have a multiplier below 1. Untouched trajectories have 1. A retained low partner has 2. A reset can have only one of these three classifications among its terminal descendants. The audit reconstructs the mass and both the terminal and reset sums of squares from these categories. Distinct resets in the same slot can have different classifications, so slot sums of squares cannot be added the same way. Run `test_safety_support.py` to check the group assignments, omissions and repeated draws.

## Observation normalization and policy outputs

The [offline check](actorAudit.json) asks how much the learned action means change **at inference** when only the observation statistics are replaced. It uses the pinned actor on CPU with recorded policy inputs and full point clouds. No actions are sent to a simulator. The actor and critic keep identical cumulative means and standard deviations on 150 input dimensions. The perception encoder has no running input normalization. The first 1,000 updates add 262,144,000 observations to 8,388,739,072 at the start, or 3.03% of the resulting count.

| Model | Observation count | Mean LR × 10⁵ | Mean σ, all 8 | Mean σ, arm | Validation actions | Over 0.9 | Over 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Start | 8,388,739,072 | — | 0.6481 | 0.5159 | 1,302,411 | 9.39% | 0.83% |
| Ordinary | 8,650,883,072 | 4.0702 | 0.6692 | 0.5474 | 1,247,790 | 10.95% | 0.99% |
| Earlier 32-step draw | 8,650,883,072 | 3.8852 | 0.6941 | 0.5656 | 1,287,019 | 11.03% | 1.12% |
| Full loss | 8,650,883,072 | 3.9712 | 0.7145 | 0.5863 | 1,307,980 | 10.45% | 1.04% |
| Matched draw | 8,650,883,072 | 3.8743 | 0.7215 | 0.5935 | 1,317,966 | 10.30% | 1.10% |
| Full loss 2k | 8,913,027,072 | 4.0296 | 0.7267 | 0.5954 | 1,292,880 | 10.82% | 1.14% |

Learning rate (LR) is sampled at the end of each update. The audit reads the next update’s starting rate and the saved optimizer’s last rate, checking every value against the runner log. Changes within individual minibatches are unobserved. The noise scale σ is the learned Gaussian standard deviation before capping. The last two columns count validation actions with at least one of seven arm components exceeding the corresponding limit before clipping, through the first terminal action of each trial. The gripper is excluded. Only the 0.9 cap was applied.

### Holding observations fixed

On the [uniform live sample](JOINT.md#fresh-continuations), compute action means for each checkpoint on the same 9,600 observations. Each comparison uses the second model as reference. The first two columns show the largest absolute change among observation means in reference standard deviations and the largest relative change among observation standard deviations.

For the remaining columns, divide each raw arm coordinate by its own reference action noise scale. Report root mean squares over the seven coordinates and all frames. The **gap** compares the two models. **Swap** measures the change in the first model alone when its input statistics are replaced with the reference statistics. **After swap** compares that modified model with the reference. **Noise** measures the change in Gaussian scale for identical standard normal draws. The expected squared difference with common noise is the squared gap plus the squared noise change before any action cap. The swap and gap columns are distances and do not add.

| Comparison | Max mean shift | Max scale shift | Gap | Swap | After swap | Noise |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary vs Start | 0.00847 | 1.17% | 1.1567 | 0.0467 | 1.1545 | 0.0881 |
| Earlier 32-step draw vs Ordinary | 0.00230 | 0.25% | 1.1858 | 0.0215 | 1.1836 | 0.0488 |
| Full loss vs Ordinary | 0.00251 | 0.64% | 1.2374 | 0.0247 | 1.2350 | 0.0889 |
| Matched draw vs Ordinary | 0.00273 | 0.65% | 1.1927 | 0.0256 | 1.1917 | 0.1134 |
| Matched draw vs Full loss | 0.00055 | 0.07% | 1.1755 | 0.0031 | 1.1751 | 0.0315 |
| Full loss 2k vs Full loss | 0.00628 | 0.87% | 1.0218 | 0.0363 | 1.0230 | 0.0387 |

The next check uses full loss and ordinary after 1,000 updates. Guided tickets came from the equal-episode score on the same live stream. They may repeat a source frame. The last two rows use [archived observations](BALANCED.md) with five actions remaining through a safety failure under the starting policy. Neither sample represents the full validation distribution. RJ45 rows are subsets.

| Sample | Frames | Gap | Swap | After swap |
|---|---:|---:|---:|---:|
| Uniform live | 9,600 | 1.2374 | 0.0247 | 1.2350 |
| Uniform live, RJ45 | 1,920 | 1.3482 | 0.0284 | 1.3430 |
| Guided | 9,600 | 1.4539 | 0.0234 | 1.4496 |
| Guided, RJ45 | 1,920 | 1.4907 | 0.0266 | 1.4868 |
| Before safety failure | 901 | 1.6167 | 0.0288 | 1.6060 |
| Before safety failure, RJ45 | 153 | 1.4378 | 0.0279 | 1.4337 |

Replacing the normalization buffers has a small immediate effect compared with the differences between the two trained policies on these frames. This test holds the learned networks fixed. It cannot determine how weighting normalization **during training** would affect optimization, or attribute a change in task success to the action mean, noise scale or learning rate.

The earlier 32-step draw in this section is `TargetTreeStableA-54000` from [the uniform-start comparison](TARGET.md#matched-1000-update-results). The combined runs inspect every eight steps.

From the training log directory, set `a` to the repository’s official directory and `root` to the bulk directory containing validation8741, balanced20 and target20. Run `CUDA_VISIBLE_DEVICES="" ./pyfast "$a/actor_audit.py" "$root" "$a/jointComparison.json"` to audit the published checkpoints. To use a new [matched audit](JOINT.md#reproduction), pass its JSON path as the last argument. The script verifies checkpoint and archived input digests. `test_actor_audit.py` checks buffer replacement by transforming the inputs independently, noise coupling, gripper exclusion and the learning-rate timeline.

## Short online check

The [36-update audit](coverageSmoke.json) uses 9,437,184 simulated transitions per arm, with no solver faults. The [ordinary reference](targetSmoke.json) uses the same start catalogs. Split runs here rank only safety risk. The earlier binary tree is reported in [TARGET.md](TARGET.md).

| Arm | Raw failures (safety / timeout) | Distinct failed terminals used | Failed starts used | Failing slots used | Safety terminals used | Safety starts used |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 2,549 (2,222 / 327) | 2,549 | 2,549 | 1,833 | 2,222 | 2,222 |
| Recursive, draw | 4,136 (2,877 / 1,259) | 1,961 | 1,888 | 1,398 | 1,730 | 1,686 |
| Recursive, full loss | 4,087 (2,736 / 1,351) | 4,087 | 2,579 | 1,744 | 2,736 | 2,156 |

The draw arm collected 2,690 failed starts in 1,806 slots. Its 2,746 failed-terminal appearances per pass include 785 repeats and omit 2,175 of the original 4,136 transitions. The full-loss arm included all 4,087 distinct failures in each of the five passes. Applying its unused systematic draw to the same rows would have retained 1,836 distinct failures from 1,765 starts and 1,313 slots. Those are the results for one recorded draw. The optimizer and the trajectories in a separate draw run can differ.

Full loss increased distinct failed terminals by 60.3% relative to ordinary, while failed starts increased by only 1.2%. For safety alone the number of used starts fell by 66. Recursion generated different continuations of shared starts, including 1,176 roots with both a success and a failure in each run. This short integration check cannot establish a difference in policy quality.

## Reproduction

For the full-length comparison, follow [the combined experiment](JOINT.md). The two long runs share the equal-episode model, guided resets and eight-step inspection interval. The procedure below refers to the earlier 32-step integration design. Only the 36-update runs compare both reductions in that design.

Use the same [target settings](TARGET.md) and the original all-step safety model for both recursive arms. The reduction adapter is local to this repository. The simulator and installed runner stay unchanged.

1. Run the ordinary arm first in `target20/runA`. Use `NIST_PPO_REDUCTION=draw` for the recursive and guided runs there. Verify all model digests.
2. In a fresh sibling `runB`, copy the two `catalog-*.pt` and `control-*.pt` reference files byte for byte from runA. Use `NIST_RISK_MODE=tree`, `NIST_PPO_REDUCTION=loss` and the runB paths for both target and split ledgers. Name this log `TargetLossStableA.log` and its validation key `TargetLossStableA-54000`.
3. Run `target_report.py VALIDATION_DIR TARGET20/runA control tree guided loss` alongside the training logs and stable.path. The full report checks the two reference copies and independently reconstructs both split forests.
4. For quick integration checks use seeds 966/967 and 36 updates. Copy the ordinary references from `checkA` to separate `checkB` (draw) and `checkC` (loss) directories. Name the logs `smokeTargetTreeStableB.log` and `smokeTargetLossStableC.log`. Run `coverage_smoke.py TARGET20` from their directory.

Run `test_weighted_ppo.py`, `test_draw_parity.py` and `test_coverage_report.py` in the pinned CPU environment. Check concentration and age accounting with `test_admitted_mass.py`.

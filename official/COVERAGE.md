# Which transitions reach PPO?

The policy is updated online. After each worker collects 32 steps on 4,096 lanes, it computes returns and generalized advantage estimates (GAE). The two workers together provide 262,144 transitions. PPO then makes five passes with four minibatches per pass before the next collection. There is no replay buffer across updates. The [criticality model](CAUSES.md) is fitted offline and held fixed throughout.

The comparison fixes [recursive sampling](TREE.md), its safety classifier, the rollout size and the optimizer budget. Each worker computes a separate normalization over its entire rollout. With n transitions and positive terminal or intermediate sampling weights w, write aᵢ = n wᵢ / Σⱼ wⱼ. The sum of a over each worker's rollout is n.

| Reduction | Which rows appear per pass | Contribution within a minibatch |
|---|---|---|
| Systematic draw | One randomized systematic draw with expected multiplicity aᵢ. Reuse that index list in all five passes. | Uniform mean over drawn rows, including repeats |
| Full weighted loss | Each row exactly once, in one shuffled order reused for all five passes | Mean of aᵢ times the corresponding individual loss |

The full version multiplies the **clipped** policy and value losses, entropy and the KL statistic used by the learning-rate controller. It uses the rollout denominator throughout and keeps the sampler's full weight range. Both arms compute advantages and observation normalization on the original collected rollout using the pinned runner's defaults. This keeps those statistics fixed as a design choice. Under fixed inputs and parameters the mean loss over a full pass matches the expectation of systematic draws. Adaptive learning rates, stochastic minibatches, gradient clipping, optimizer state and subsequent policy rollouts can all differ. This comparison cannot guarantee an unbiased policy gradient or an improvement in validation success.

## Auditing coverage

Both arms generate a permutation and the same kind of systematic draw. In the full-loss arm only the permutation feeds the optimizer. Recording the unused draw shows exactly which transitions that draw would have omitted **on those same collected batches**. The unused draw has its own offset generator. The full-loss arm has no omitted transitions. In the draw arm the logged multiplicity is the actual multiplicity for each pass.

Coverage counts separate failed terminal transitions, different resets that led to a failure, and initial slots. Each reset has a unique worker, tick and lane identity. Each descendant inherits that identity when copied. The same initial slot can be drawn many times. The audit checks the per-slot and per-cause totals against the independent training ledger, matches total masses and root counts to the split forest, and verifies that logged optimizer appearances agree with the selected reduction. Counting only terminal transitions is a diagnostic. Earlier steps can also receive a learning signal through GAE, and a sampled step can have a small or clipped gradient.

The CPU test compares a full update with all weights equal to one against the installed PPO implementation. It checks losses, model and optimizer states, normalization inputs and random state. A separate calculation explicitly replicates six weight levels in integer proportions and compares losses and gradients. In a synthetic draw with missing terminals the coverage test also rejects a broken lineage.

## Reproduction

Use the same [target settings](TARGET.md) and the original all-step safety model for both recursive arms. The reduction adapter is local to this repository. The simulator and installed runner stay unchanged.

1. Run the ordinary arm first in `target20/runA`. Use `NIST_PPO_REDUCTION=draw` for the recursive and guided runs there. Verify all model digests.
2. In a fresh sibling `runB`, copy the two `catalog-*.pt` and `control-*.pt` reference files byte for byte from runA. Use `NIST_RISK_MODE=tree`, `NIST_PPO_REDUCTION=loss` and the runB paths for both target and split ledgers. Name this log `TargetLossStableA.log` and its validation key `TargetLossStableA-54000`.
3. Run `target_report.py VALIDATION_DIR TARGET20/runA control tree guided loss` alongside the training logs and stable.path. The full report checks the two reference copies and independently reconstructs both split forests.
4. For quick integration checks use seeds 966/967 and 36 updates. Copy the ordinary references from `checkA` to separate `checkB` (draw) and `checkC` (loss) directories. Name the logs `smokeTargetTreeStableB.log` and `smokeTargetLossStableC.log`. Run `coverage_smoke.py TARGET20` from their directory.

Run `test_weighted_ppo.py`, `test_draw_parity.py` and `test_coverage_report.py` in the pinned CPU environment.

# Long training with limited safety splits

## Protocol fixed before training

**Question.** With the original objective and optimizer settings, does a smaller amount of safety-based branching produce a sustained advantage after an initial decline? The earlier [combined run](JOINT.md) continued for 2,000 updates. It also changed the reset distribution and used stronger branching.

### Training budget and evaluation

Start both arms at the same verified 53,000 policy and optimizer. Each arm makes 6,000 further updates with two workers, 4,096 environments per worker, 32 transitions per rollout, five passes and four minibatches per pass. The budget per arm is 1,572,864,000 simulator actions. Both arms use seeds 66 and 67, the same training catalogs, material arrays, initial assignments and uniform task and within-task reset probabilities. Seeding is paired, but trajectories can diverge immediately. There is one training trajectory per arm.

Use the original assembly reward, auxiliary terms, γ = 0.995, GAE λ = 0.9, entropy coefficient 0.006 and target KL of 0.01. Train for up to 350 actions per episode without the evaluation cap and bootstrap pure training time limits. Both arms use the [full PPO loss](COVERAGE.md), including every step in each pass. Ordinary uses all ones. Both retain the installed observation and advantage normalization. The [unit test](test_weighted_ppo.py) checks the unit reduction against the installed PPO update, including parameter changes, optimizer state and the random stream.

Measure the start and both arms every 1,000 updates on the same validation8741 bank. Use stochastic actions, the 0.9 execution cap and at most 375 actions. There are 4,096 trials per task and 20,480 in total. A clean success requires assembly without a safety failure. Every comparison checks identical initial slots and observations. A model is released only after all contributing trajectories clear the solver check. Each point reports the seven-joint average action standard deviation, gripper deviation and actual proportion of arm actions exceeding the cap.

### Branch allocation

Only the treatment arm can split. The [fixed three-class model](CAUSES.md) provides the safety score, independent of the learner. There is no action selection by this model. The [allocation code](light_split.py) inspects active states every eight actions on each worker and within each task. For each inspection, let n count states with positive age and weight 1 or 1/2.

1. Select up to floor(n / 100) high scores, prioritizing higher scores. Assign each selected source two children, including the continuing source.
2. Among the first floor(n / 400) ranks, a unit-weight source may receive four children instead. A half-weight source can only split into two. A terminal leaf weighs at least 1/4, so any one reset can have at most four leaves. These limits apply across repeated inspections.
3. Each extra copy needs a separate group of four previously untouched unit-weight lanes. Take these from the lowest scores outside the upper one percent within the task. Allocate two-way splits first. Use remaining groups in pairs for four-way upgrades in rank order. If even two-way capacity is short, only the highest-ranked requests are served.
4. Within each low group, replace one lane uniformly at random using an independent generator seeded with the worker seed plus 820,000. The other three each receive 4/3 and remain ineligible for further branching. Every low lane has expected surviving weight (3/4)(4/3) = 1. Each source divides its own weight equally. The runtime checks mass in integer twelfths and the learner uses floating point weights.
5. The copy receives the source state, history, materials, elapsed episode time and original reset identity. It samples its own future actions. Before replacing an unfinished trajectory within a rollout, [bootstrap its last step](branch_bootstrap.py) from its original state. Its interruption is never counted as a failure. Earlier transitions retain the weights they had at collection.

Both ordinary and split trials use the same base reset probabilities. Conserving conditional mass at a split does not imply that the complete PPO gradient is unbiased. Rollout normalization, clipping, value approximation, common histories and a changing policy still matter.

### Reading the curve

The primary series are the equal-task success rate and the same-budget difference between the split and ordinary arms. Also compare each point with the starting policy. Use 5,000 paired resamples of initial slots within task for descriptive 95% intervals. Repeated occurrences of the same slot move together, and the same resample is applied across all checkpoints in each contrast. These intervals omit training variation and are pointwise. They do not correct for choosing a peak after seeing the trajectory.

Keep both arms running through 6,000 updates regardless of an early validation decline. Average the 5,000 and 6,000 points and subtract the average of the 3,000 and 4,000 points. Apply this contrast to the split success rate and to its advantage over ordinary. If both changes are within ±0.2 percentage points, mark the curve provisionally level. If either improves by more than 0.2 points, plan another 2,000 updates per arm. Otherwise record continued decline. This scheduling rule does not test equivalence or prove convergence. A rising advantage can result from a falling ordinary curve. Report the absolute rates as well.

The [curve script](light_curve.py) reports a decision only after both arms have at least six paired observations. If the study is extended, repeat the decision only after two more matched points. At eight points compare the 7,000–8,000 mean with the 5,000–6,000 mean. An odd final point stays visible on the plot but does not enter a new decision until its partner is measured. The [training audit](light_report.py) verifies the optimizer, catalogs, per-weight counts, replacement records and actual failure coefficients. The earlier 36-update checks use separate seeds 966 and 967 and are excluded from the production budget.

## Additional comparisons specified before the first validation

The [history analysis](light_history.py) compares the last two matched success rates, averaged, with the first 1,000-update reading. It does this for the split arm, the ordinary arm and their difference. Each contrast combines outcomes on the same trial before estimating a pointwise paired interval. This addresses whether the first reading missed a later recovery.

For a separate look across the whole curve, pair all checkpoints with the same starting slots in each of the 5,000 resamples. For each resample compute both the split-minus-start and split-minus-ordinary differences at every measured post-start point. Subtract the observed differences and retain the largest absolute deviation, in percentage points. The 95th percentile of these maxima, rounded up to an observed order statistic, gives a common half-width around each estimate. This approximate simultaneous band accounts for inspecting those two series together at the reported length. It excludes training variability, repeated decisions to extend, other metrics and earlier configuration selection. It does not affect the scheduling rule.

## Reproduction

Use the pinned Isaac Lab simulator with the [two-worker setup](JOINT.md#reproduction). Keep raw logs, validation records, classifier weights and policy checkpoints outside the repository. From the log directory, set `a` to this source folder and `root` to the bulk data directory containing target20, rollouts and validation8741.

1. Set `NIST_REWARD=five-official`, `NIST_CAP=0`, `NIST_LIGHT=1`, `NIST_PPO_REDUCTION=loss`, `NIST_CONTINUE` to the verified 53,000 policy and `NIST_RISK_PREFIX` to the StableScale20 prefix for the catalog diagnostic. Leave the RJ45 quota override, combined reset proposal, half-run option and alternative probe policy unset.
2. Use a fresh `target20/longCheck` for 36 updates with seeds 966 and 967. Copy the rank catalogs from checkA. For production use a fresh `target20/longRun`, the runA catalogs for workers 66 and 67 and 6,000 updates. Set `NIST_TARGET_DIR` to the appropriate directory. Both arms of the same length share only the immutable catalogs. They retain their own draw and coverage records.
3. Use `NIST_RISK_MODE=control` for ordinary, with the split classifier and split audit unset. For limited splitting set `NIST_RISK_MODE=tree`, `NIST_BRANCH_CAUSE` to StableEqual20.pt and `NIST_SPLIT_AUDIT` to the training directory’s tree-36 or tree-6000 prefix. The scalar output used for splits is the three-class model’s safety probability.
4. Run the [trainer](train.py) with two synchronized workers of 4,096 environments. The short log stems are `smokeLongControlA` and `smokeLongLightA`. The production stems are `LongControlStableA` and `LongLightStableA`. Use the same 53,000 checkpoint for all four initializations.
5. Follow the [fixed evaluation protocol](README.md#evaluation-protocols) for each verified checkpoint at 54,000 through 59,000 in increments of 1,000. Write results with the production stem and checkpoint number separated by a hyphen. The log stem adds the prefix `quick-`. Do not run the training sampler or update optimizer parameters during evaluation.

Run the following checks with CPU execution.

    export CUDA_VISIBLE_DEVICES=""
    ./pyfast "$a/test_light_split.py"
    ./pyfast "$a/test_branch_transition.py"
    ./pyfast "$a/test_weighted_ppo.py"
    ./pyfast "$a/test_light_report.py"
    ./pyfast "$a/test_light_curve.py"
    ./pyfast "$a/test_light_history.py"
    ./pyfast "$a/test_light_training.py"
    ./pyfast "$a/light_report.py" "$root/target20" control 36 > lWarmC.json
    ./pyfast "$a/light_report.py" "$root/target20" tree 36 > lWarmT.json
    ./pyfast "$a/light_report.py" "$root/target20" control 6000 > lMainC.json
    ./pyfast "$a/light_report.py" "$root/target20" tree 6000 > lMainT.json
    ./pyfast "$a/light_curve.py" "$root/validation8741" 6 6 > longCurve.json
    ./pyfast "$a/light_plot.py" longCurve.json longCurve.png
    ./pyfast "$a/light_history.py" "$root/validation8741" longCurve.json > longHistory.json
    ./pyfast "$a/light_training.py" "$root/target20" longCurve.json > longTraining.json

The last two arguments to the curve script give the numbers of evaluated 1,000-update points for the split and ordinary arms, respectively. For a partial review use the available prefixes. The zero point always comes from the verified starting policy. The [training summary](light_training.py) requires both completed runs. It checks that both start on the same catalogs and initial observations and links training counts to every evaluated checkpoint.

# Stepwise criticality on a pretrained AlphaNIST policy

The question is whether selecting a risky **action** during PPO improves the original 20-task success rate. We use the independent MuJoCo implementation described in WARM.md. No extra forces, changed noise scale, or manual state changes. The earlier reset-only model is excluded from the primary result.

## Reproduce
Prepare a clean run following WARM.md through bash base317.sh, skipping warm_pair.sh. Then run in order from the repository root:

    source env317.sh
    bash steps_collect.sh
    python step_model.py
    python step_probe.py
    python -m unittest test_choice test_pilot
    python step_train.py
    bash collect.sh step eval
    bash collect.sh step_gate eval
    python step_report.py

Use the same MuJoCo 3.17 plugin throughout. The replay checks match the reference first-terminal status and length for every row. The checks on failure counts in step_model.py target this specific bank and runtime. Save outputs separately for independent replications.

## Labels and observations
All steps up to and including the terminal transition inherit that episode's failure bit (safety or timeout). The classifier sees 960 current point coordinates/features, five 30-component proprioceptive frames from the policy input and eight raw action components before execution. This preserves joint and command history available at decision time. No future frames or time-to-termination feature. The model is a standardized two-hidden-layer MLP (256 units each). Each of 20 epochs uses all positive steps and a fresh Bernoulli 1% sample of negative steps. Adjust posterior odds by 0.01 to compensate for subsampling. Calibration is empirical. Longer episodes contribute more steps.

[Metrics](step_metrics.json) show substantial overfit. Training AUC is 0.989 on 83 failed episodes. Evaluation AUC is 0.624 on 39 failed episodes, dropping to 0.611 at least ten steps before termination. These are step-weighted metrics, with correlated observations. [Action probe](step_probe.json) scores eight independent alternatives per recorded observation without executing them. Replacing the actual score by their mean barely changes overall AUC. Of 3,200 frozen trajectories, 1,422 had an eligible pool after the first step. This estimates trigger frequency on the frozen trajectories only. Counterfactual outcomes remain unknown.

## Training and evaluation
Restore the 12,500-iteration model including critic and normalizer. Use fresh Adam at 1e-5 for 40 updates of 256 x 32 transitions, with uniform reset sampling. At each step draw eight independent actions from the current policy. Once per episode at most, after the first step, when any candidate reaches the training score 90th percentile, sample index i with probability q_i = 0.2/8 + 0.8 C_i / sum(C). Otherwise choose uniformly. Retain 1/(8 q_i) for the selected intervention through termination, propagating it back over the same episode's GAE segment in this batch. Reset on done. Actor and value losses use the ratio, advantage normalization uses relative weights. PPO log probabilities use the original Gaussian.

For a fixed candidate pool the weighted expectation equals the uniform pool average. This identity does not guarantee unbiased PPO updates or monotonic improvement. Normalization, clipping, bootstrap and policy changes across batches matter. ESS is computed on transition weights and does not count independent episodes.

Evaluate the final specialist and a separate closed-loop router on the same 3,200 stratified resets with the same indexed Gaussian draws as the frozen policy. No candidate selection at evaluation. The router checks the nominal proposal at every step and substitutes the specialist action using the same noise when the threshold is reached. Routing changes the policy. Report repairs and regressions separately. This single-seed evaluation bank was also used for simulator diagnostics.

## Exponential proposal
Run python sharpen_probe.py on the training replay, then bash run_sharp.sh for the second specialist and router. This run keeps the same trigger, uniform fraction, checkpoint and budget. The proposal now uses 0.2/8 + 0.8 softmax(36 C) for the raw two-class failure probability C before odds correction. The ordering and trigger are unchanged by the monotone correction. The fixed scale avoids amplifying near-ties by their inverse within-pool standard deviation.

[Training-only sweep](sharpen_probe.json) uses the first eligible pool after the first step per trajectory. The raw and corrected rows use the paper's 0.5 cutoff, inverse temperature 3 and 1% uniform floor. The exp rows use the raw probability, the original pilot trigger and 20% floor. exp36 gave median peak probability 1.85 times uniform and conditional ESS fraction 0.744, estimated as the reciprocal of the average conditional second moment of the ratio. The odds rows are diagnostics. Stronger preference does not establish that the selected actions cause more failures.

## Same-state action branches
After steps_collect.sh, run bash branch.sh and python branch_fit.py with env317.sh sourced. Only training-bank episodes are eligible. Use all 83 failed episodes and 83 successful episodes matched by task and reset family. Replay recorded raw actions and check terminal status and length. Save the complete simulator wrapper state before actions 1, 2, 5, 12 and 25 steps from the end (when available), plus the second decision. Deduplicate overlapping ticks. Time to terminal selects diagnostic prefixes only and is never a feature. This deliberately enriches difficult and late states.

For each prefix, clone physical state, clock, task index, last action, gripper latch and five-frame history. Check that the observation agrees with the recording. Draw eight fresh nominal actions. After the first action, use the same fresh sequence of Gaussian innovations in all surviving siblings, with each sibling's own evolving policy mean. Preserve the original horizon. The original recorded action is excluded from the eight so that a failure selected by construction cannot dominate the pool.

Split by original episode into five folds. For each fold train from scratch on other parents only, including normalization. Compare a small MLP on all original labeled steps from these parents, the same architecture on branch actions with terminal labels, and branch classification with an extra logistic loss on failure/success action pairs. These are diagnostics with different numbers of training examples. The original-step control is retrained on the matched subset to avoid parent leakage from the full frozen classifier. Models fitted afterward on all branch data are saved separately.

Macro AUC averages within-pool failure versus success rankings over mixed pools only, with half credit for ties. Also compute the exact expected failure fraction under uniform and exp36 (20% floor) selection of the first action on **all** sampled pools without a trigger. These are conditional diagnostics for selected prefixes with one continuation seed per pool. They do not estimate deployment success, the PPO effect, or an unbiased global failure probability.

### Additional controls and limitations
Run bash branch_replay.sh after branch.sh has finished, then python branch_oof.py. Replay verifies the original recorded raw actions from each restored prefix, including subsequent proprioception, termination time and reason. This control does not use the eight fresh actions.

[Cross-fitted comparison](branch_comparison.json) adds the original full StepRisk training recipe, excluding all steps from held-out parents in each fold. Original episode IDs correspond to task index times 320 plus the reset row. The full model and small branch MLP differ in architecture, class balance and training sets. [Matched-subset comparison](branch_results.json) uses the small MLP throughout. All rankings are from held-out parents. Intervals use 10,000 paired resamples of parent IDs conditional on fixed out-of-fold predictions. They omit retraining uncertainty. Exponential selection also depends on score calibration.

Of 857 pools (6,856 continuations), just 60 from 43 parents had both outcomes. Mean within-pool AUC was 0.532 for the full step model, 0.478 for the smaller matched original-step model, 0.446 for the branch-only model and 0.381 with added ranking loss. This pilot gives no evidence of improved generalization from branch-only fitting. Simulation instability warnings occurred. As upstream, resets detected through physics time discontinuities and nonfinite states count as safety failures. Do not interpret them as physical accidents.

After both main evaluations run python compare_step.py --primary-only. After uniform and beta evaluation run python compare_step.py for all four standalone policies. A comparison from A to B counts repairs and regressions relative to A.

The diagnostic command bash branch_repeat.sh reuses the 60 pools that had mixed outcomes on the initial draw. It holds the original eight actions fixed, changing only the suffix innovations in four additional repeats. Each stream remains shared across siblings. [Results](branch_repeat.json) describe these selected pools only, including a paired failure-rate difference that gives each pool equal weight. The original 60 pools were selected using outcomes, so these repeats are not a test of a learned policy.

The --primary-only option to compare_step.py retains the historical comparison of the two action experiments. Its default now compares the environment-only runs in STATE.md.

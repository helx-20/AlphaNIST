# Frozen policy and first continuation round

See [STEP.md](STEP.md) for the current method. Use this page through base317.sh only for its setup.
Use [AssembleNIST](https://github.com/suniique/assembly-nist/tree/eb5d15e004591d380c0d521da67e025ebee37703) as an independent implementation of AlphaNIST. Its best listed shared checkpoint is 12,500 iterations, 98.7% reported success. This is the *starting policy*. Earlier from-scratch smoke runs only checked software.

## Setup
Copy assets as in README.md. We generated all reset states once with the pilot packages, then reused those same files for both simulator comparisons. Keep the old and new plugins separate. From the repository root on Linux with Python 3.11, g++ and PyTorch 2.10 compatible CUDA wheels:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-pilot.txt
source env.sh
bash source/plugin/build.sh
bash frozen_banks.sh
mkdir -p weights frozen317
ln -s ../frozen/banks frozen317/banks
cp upstream/checkpoints/e8192_it12500.pt weights/baseline.pt
python verify_base.py
python3.11 -m venv .check
.check/bin/pip install -r requirements.txt
mkdir -p .check/plugin
cp source/plugin/{build.sh,assemblenist_sdf.cc} .check/plugin/
PYTHON="$PWD/.check/bin/python" bash .check/plugin/build.sh
bash base317.sh
bash warm_pair.sh
```

Use fresh directories. The release lacks Adam state and current adaptive LR. All three arms restore all 48 tensors including critic, log std and normalization. PPO uses fresh Adam at 1e-5, with a 1e-5 cap and the upstream floor. Keep the checkpoint's late-phase action-rate penalty from the first continuation step. The three 40-iteration runs (256 environments x 32 steps) use separate GPUs for learning and CPU MuJoCo for simulation. The checkpoint, resets, labels, and intermediate models stay local.

## Data and estimator
Each task has 64 new training resets and 32 disjoint evaluation resets per family. The seed namespace is rsi_frozen_v1. Every entry is rolled out once from t=0 through first terminal outcome. Nominal and all continuations use the same Gaussian draws indexed by task, split, reset row and timestep. A reset receives one label from the entire episode, including safety failures and timeouts. No late-step selection. This stratified 3,200-episode evaluation differs from upstream sampling with replacement. N4 reset construction uses 40 SDF search points. Fine-step simulation uses 20 per the saved configuration.

The criticality network uses standardized reset state, task and family. Fit 12 shuffled passes of unweighted BCE on 6,400 frozen-policy outcomes. Report held-out AUC, Brier score and failure count in the highest-risk 10%. A smoothed task/family frequency and constant training failure probability provide controls. Evaluation outcomes do not train the predictor. The same evaluation bank was used to diagnose simulator compatibility, so a fresh test is advisable before making publication claims.

## Paired comparison
All methods start with the same one observation per training entry. Beta updates its success histories online. The risk arm freezes the learned proposal for one round, with 20% uniform mixture, and applies the original draw ratio to each transition as in README.md. This uses AlphaNIST PPO instead of Go2 offline Filter-BC. It tests the specialist independently before any routing. No test-set checkpoint selection.

The third arm uses uniform reset sampling. All three arms keep the same number of control steps, not necessarily the same number of completed episodes. A single random seed is a pilot. After completion, run `source env317.sh && python paired.py` to verify exact initialization, count repaired versus regressed trials and compute unadjusted exact McNemar tests for discordant pairs. These are exploratory comparisons.

In addition to each standalone specialist, report an episode-start gate. Route a reset to the specialist if predicted failure probability is at least the 90th percentile of training reset scores. Otherwise retain the frozen nominal action sequence for that episode. The decision is fixed before the first action, so whole-episode outcomes can be combined offline for exactly the same initial state and action noise. This is not stepwise switching. The threshold was set before continuation results, with no search over evaluation outcomes.

## Baseline compatibility
The verified release SHA-256 is eb2cd4e9aacda2d26d23c059570522559e9fcd812a64f0aef60daea83408581e. On the same evaluation resets with the same per-row random noise, MuJoCo 3.12.0 / NumPy 1.26.4 yielded 2,995/3,200 including only 1/160 on N16. MuJoCo 3.17.0 / NumPy 2.1.2 with a rebuilt plugin gave 3,161/3,200 (98.78%), 34 safety terminations and 5 timeouts, including 158/160 successes on N16. Dependencies changed together. Attribution to a specific package is untested. See environment_comparison.json. Recreate the old diagnostic only with `source env.sh; unset ROLLOUT_ROOT ASSEMBLENIST_SDF_PLUGIN; bash collect.sh base eval` before running compare_envs.py. Do not combine labels from different simulator stacks.

MuJoCo emitted numerical warnings during collection. The environment counts detected non-finite states or time discontinuities as safety terminations, along with excessive joint velocities. These are simulator failure labels, not a diagnosis of physical failure.

### Frozen classifier diagnostic
The 6,400 training rollouts had 83 failures (75 safety and 8 timeout). On 3,200 evaluation resets, the network ranked only 2/39 failures in the top 320 (3.9 expected at random). AUC was 0.537. Brier loss 0.01237 was worse than the constant training prevalence predictor (0.01204). See frozen_metrics.json. The continuation is an experimental test of this proposal, not an endorsement.

To check recurrence independently, run `source env317.sh && python repeat.py`. Each original training failure is paired with a random original success of the same task and reset family, without replacement. Both get eight new independent Gaussian action-noise sequences. These 1,328 diagnostic outcomes are excluded from risk training, PPO, and the 3,200-trial evaluation. Pairs, not individual repeats, are the units of comparison.

Run order: warm_pair.sh now trains and evaluates risk_iw first. The standalone result and the training-quantile gate are written to method_results.json by `python paired.py --method-only`. Controls follow. In the first run the controls had already started, so they were suspended after 22 Beta and 11 uniform iterations to prioritize the method. The three training processes have separate run directories and no shared mutable model or sampler.

### Matched recurrence under fresh noise
Using the frozen policy, 18 of 83 initially failed resets failed again at least once in eight retries, versus 6 of 83 matched successes. Total failures were 26/664 and 10/664 (difference 2.41 percentage points). In 16 pairs the initially failed reset failed more often, in 62 equally often, and in 5 less often. The paired percentile bootstrap interval was 0.15 to 4.67 points, while the two-sided exact paired sign-flip test gave p=0.058. These different methods need not agree near the threshold. Treat the signal as exploratory, not proof of learnable risk or a population correlation estimate.

Of 75 pairs matched on an initial safety termination the totals were 25/600 versus 8/600. For the eight pairs with an original timeout they were 1/64 versus 2/64. Repeat failures were recorded as counts only, so the new failure types are unknown. Run `python recurrence.py` after repeat.py under env317.sh to reproduce recurrence_results.json.

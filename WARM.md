# Frozen policy and first continuation round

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

Use fresh directories. The release lacks Adam state and current adaptive LR. Both arms restore all 48 tensors including critic, log std and normalization. PPO uses fresh Adam at 1e-5, with a 1e-5 cap and the upstream floor. Keep the checkpoint's late-phase action-rate penalty from the first continuation step. The two 40-iteration runs (256 environments x 32 steps) use separate GPUs for learning and CPU MuJoCo for simulation. The checkpoint, resets, labels, and intermediate models stay local.

## Data and estimator
Each task has 64 new training resets and 32 disjoint evaluation resets per family. The seed namespace is rsi_frozen_v1. Every entry is rolled out once from t=0 through first terminal outcome. Nominal and both continuations use the same Gaussian draws indexed by task, split, reset row and timestep. A reset receives one label from the entire episode, including safety failures and timeouts. No late-step selection. This stratified 3,200-episode evaluation differs from upstream sampling with replacement. N4 reset construction uses 40 SDF search points. Fine-step simulation uses 20 per the saved configuration.

The criticality network uses standardized reset state, task and family. Fit 12 shuffled passes of unweighted BCE on 6,400 frozen-policy outcomes. Report held-out AUC, Brier score and failure count in the highest-risk 10%. A smoothed task/family frequency and constant training failure probability provide controls. Evaluation outcomes do not train the predictor. The same evaluation bank was used to diagnose simulator compatibility, so a fresh test is advisable before making publication claims.

## Paired comparison
Both methods start with the same one observation per training entry. Beta updates its success histories online. The risk arm freezes the learned proposal for one round, with 20% uniform mixture, and applies the original draw ratio to each transition as in README.md. This uses AlphaNIST PPO instead of Go2 offline Filter-BC. It tests the specialist independently before any routing. No test-set checkpoint selection.

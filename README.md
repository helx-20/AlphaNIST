# AlphaNIST RL pilot
Franka R16 rod insertion, MuJoCo. Upstream code in source/ from Tao Sun, https://github.com/suniique/assembly-nist commit eb5d15e004591d380c0d521da67e025ebee37703 (MIT, see source/LICENSE). Assets excluded, see source/THIRD_PARTY.md. This is an independent simulator, not the authors' Isaac Lab implementation.

AlphaNIST https://arxiv.org/abs/2610.13354 reports 86.9% **evaluation** at 8K environments after 25K iterations across 20 tasks. Do not compare pilot training reset success to this figure. PPO uses 32 steps, 5 epochs and 4 minibatches. Success once at <1 mm without simultaneous safety failure, minus normalized control costs. This simulator clamps torques, terminates on velocity or numerical violations, and bootstraps timeouts. Disable the reproduction's extra late action-rate penalty for comparisons.

## Reproduce the upstream smoke run
Use Python 3.11 with torch 2.10, numpy 1.26.4, scipy, mujoco 3.12.0 and g++. The local env.sh expects a venv at .venv. Copy assets from the pinned checkout after checking their licenses.
```bash
git clone https://github.com/suniique/assembly-nist upstream
git -C upstream checkout eb5d15e004591d380c0d521da67e025ebee37703
cp -r upstream/assets source/
source env.sh
bash source/plugin/build.sh
python source/scripts/build_banks.py --tasks R16 --workers 24 --per-family 128 --eval-per-family 64
python -m assembly_policy.train --tasks R16 --envs 256 --nthread 24 --iters 30 --save-every 10 --action-rate-coef 0 --run-dir runs/upstream-beta --no-eval
python -m assembly_policy.evaluate --policy runs/upstream-beta/model_000030.pt --tasks R16 --nthread 16 --out runs/upstream-beta/eval.json
```

## Whole-episode pilot
After building the R16 banks above, run `python test_pilot.py`, then `bash pilot.sh MODE` separately for uniform, beta, risk and risk_iw. Use fresh run directories. All four use full 375-step clocks from reset, seed 0 and 40 x 256 x 32 control steps, no extra action-rate cost. The upstream smoke used desynchronized initial clocks. CPU-only: set CUDA_VISIBLE_DEVICES="" and tune MKL_NUM_THREADS/OMP_NUM_THREADS after sourcing env.sh.

- uniform targets p=1/M on 640 training entries. beta follows AlphaNIST Eq. 4 with floor 1e-4 and last 50 outcomes. Both use unweighted PPO.
- risk and risk_iw fit one BCE label per completed episode, attached to its reset entry. Success=0, timeout or safety failure=1. No last-four-step window or repeated labels proportional to length. Episodes may span PPO updates. Inputs are standardized reset qpos/qvel plus task and reset-family one-hot, only used by the sampler. CPU MLP 64/64. After each PPO update with at least 128 new completions, train 12 batches of 256 from the last 8192 outcomes. Starts uniform, then q=.2/M+.8*C/sum(C).
- risk_iw uses the draw-time p/q on every transition, including the terminal one. The current and prefetched slots carry separate ratios. One mean normalization across the rollout, weighted advantage moments, clipped actor and critic losses. GAE, reward, observation normalization and adaptive KL remain upstream. Entropy uses a state-independent std. This is a self-normalized PPO approximation, not exact trajectory resampling or an unbiased failure-gradient estimator. risk uses the same sampler without correction. Only local vector slots support these two modes.
- Log q bounds after refresh and raw max ratio and transition ESS fraction for the collected rollout. Prefetch delays the change. Resume starts new episodes and does not restore live slots. Evaluate sampled actions on the held-out bank (5 seeds x 32 trials), never select by on-training success. This is a smoke test, not evidence of convergence.

# AlphaNIST RL pilot

**Current experiment: [stepwise criticality](STEP.md)**. The reset-only predictor below is an earlier diagnostic.

**Start with [WARM.md](WARM.md) for pretrained continuation.** The original short runs below are software tests only.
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

### R16 pilot results (46a81ba)

| Sampling | Successful / completed training episodes | Held-out wins / 160 | Held-out safety terminations / 160 |
| --- | ---: | ---: | ---: |
| uniform | 87 / 892 | 12 | 14 |
| beta | 815 / 1618 | 23 | 7 |
| risk | 94 / 928 | 18 | 21 |
| risk_iw | 85 / 919 | 20 | 13 |

Recompute with `python summarize.py`. Equal steps, different episode counts. In evaluation 11, 22, 18 and 20 wins respectively came from partial insertion. One near-mating win each for uniform and beta. None from loose, pickup or in-hand. Risk sampling remained close to uniform (minimum transition ESS fraction 0.997 in both risk arms, hypothetical in the unweighted arm). There is no demonstrated advantage over beta. The five evaluation seeds sample resets with replacement, not five training runs.

### Shared 20-task integration test
Run `bash build20.sh`, then `bash smoke20.sh beta` and `bash smoke20.sh risk_iw`. After each training completes, `python check20.py MODE` checks slot coverage and evaluates only 5 trials per task on a separate bank, using one seed. This small diagnostic is not the 3200-trial paper protocol. Train with 8 entries per family and task, evaluate from 4 per family and task. Each arm uses 128 environments for 40 iterations. Results are for wiring checks only.

MuJoCo 3.12.0 raised `mjc_SDF: too many contact points` generating partial N4 resets at the upstream 80 initial search points (header mjMAXCONPAIR=50). N4 now uses 40 like other nuts, during reset generation. Fine-step rollout overrides this setting with 20 points in both versions. This changes N4 reset generation and may affect contact fidelity. The remaining 19 task settings are unchanged.

### Interpreting the shared pilot
Each arm trained a single policy for all 20 tasks. Both completed 163,840 control steps. Beta finished 450 episodes with 57 successes and visited 41.75% of the training entries. Risk with correction finished 440 episodes with 54 successes and visited 41.875%. All 20 tasks had completed episodes in each arm. The two sets of training outcomes were sampled differently.

Risk had 420 completed labels available at the last fit. Its final largest proposal probability was 4.17 times the smallest. Because of delayed starts and prefetched resets, the weights applied within the 40 iterations varied much less than this final proposal suggests. The largest raw ratio on a collected step was 1.42. Minimum within-rollout transition ESS divided by rollout size was 0.996. Repeated steps from an episode share a weight, so this is a concentration diagnostic, not an independent episode count. Metrics on the uncorrected risk arm of R16 describe hypothetical weights.

The shared task state layout is checked when constructing the vector environment. For each joint group, qpos and velocity offsets must agree across all tasks. The evaluation uses the same layout as training. To regenerate portable results from the six completed run directories, run `python report.py`. The resulting `pilot_results.json` includes evaluation breakdowns and SHA-256 hashes of the local final policies. Training checkpoints and bank files are not tracked.

| Shared policy | Held-out wins / 100 | Safety terminations / 100 | Partial wins / 18 | All other starts / 82 |
| --- | ---: | ---: | ---: | ---: |
| Beta | 8 | 16 | 8 | 0 |
| Risk with p/q | 9 | 8 | 9 | 0 |

Both policies saw the same evaluation resets. One extra win on a single run does not establish a gain. The next meaningful test is whether either policy learns beyond partially inserted starts, with more training steps and independent training seeds.

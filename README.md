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
python -m assembly_policy.train --tasks R16 --envs 256 --nthread 24 --iters 30 --save-every 10 --run-dir runs/upstream-beta --no-eval
python -m assembly_policy.evaluate --policy runs/upstream-beta/model_000030.pt --tasks R16 --nthread 16 --out runs/upstream-beta/eval.json
```

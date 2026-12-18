# Official NIST migration (pilot only)

IsaacLab release/3.1.0 at 2b21af59b17d7dd645db68b61eb457d396cfbf9f, locked kitless Newton and RSL RL extras 6.0.0.2. Install the source checkout and its locked dependencies in Python 3.12. From a writable run directory use the environment's Python:

    python /path/to/official/test_guard.py
    NIST_CAP=0.9 python /path/to/official/train.py --seed 42 --num_envs 128 --max_iterations 4

Set NIST_CAP=0 for the unbounded counterpart. The guard caps a copy of the sampled normalized arm action using the official actuator velocity times damping divided by stiffness and relative action scale, times the factor. Finger unchanged. PPO stores latent actions. This is a steady-state proxy, not a guarantee on measured velocity.

Both arms exclude solver_fault from reset monitoring. The default uses official 32-step PPO with provisional local updates. Each checkpoint is staged as .unverified and becomes a .pt only once every lane has terminated at or after the checkpoint tick, without solver faults. A fault aborts the run before its next update. Discard all unverified states, results and logs for learning or evaluation. Only resume from a verified checkpoint, with fresh resets and a new seed. A final frozen stochastic tail closes outstanding episodes without further updates. The tail is charged separately. Use only local tensorboard logging and one GPU. AUDIT counters are cumulative solver faults, done, abnormal, success, clipped actions by lane-step. Flags need not be disjoint. These are training diagnostics only.

The earlier episode queue at c69edca delayed rows until episode closure. Its 24-window 512-lane pilots (seed 42) showed substantial pre-update KL on older rows and both learning rates reached the floor. Do not use those checkpoints. check_run.py audits those historical FILTER logs only. test_commit.py checks the new staging and late failure path.

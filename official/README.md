# Official NIST migration (pilot only)

IsaacLab release/3.1.0 at 2b21af59b17d7dd645db68b61eb457d396cfbf9f, locked kitless Newton and RSL RL extras 6.0.0.2. Install the source checkout and its locked dependencies in Python 3.12. From a writable run directory use the environment's Python:

    python /path/to/official/test_guard.py
    NIST_CAP=0.9 python /path/to/official/train.py --seed 42 --num_envs 128 --max_iterations 4

Set NIST_CAP=0 for the unbounded counterpart. The guard caps a copy of the sampled normalized arm action using the official actuator velocity times damping divided by stiffness and relative action scale, times the factor. Finger unchanged. PPO stores latent actions. This is a steady-state proxy, not a guarantee on measured velocity.

Both arms request solver_fault exclusion from the reset monitor. PPO preserves 32-step rollout GAE but delays release of transitions until the episode ends. Faults discard the entire stream segment, including prior windows. Pending tails at shutdown are unused. Only released rows enter optimization, advantage normalization and actor/critic observation updates. This changes batch sizes and can introduce policy lag for long episodes. Do not call this exact upstream training. The runner's ordinary telemetry is not a filtered evaluation. Single GPU feed-forward only, no resume of pending data. Pilot under validation.

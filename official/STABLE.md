# Five-task comparison from model_53000

The baseline achieved 98.68% on validation8741. Treat the recent five-task average as a practical plateau. Further gains are possible.

## Frozen classifier

The checkpoint digest and three disjoint bank digests are in risk53000.json. Training, validation and diagnostics used 40,960, 20,480 and 20,480 episodes, with 604, 261 and 305 failures respectively. Collection used the evaluation action limit of 0.9 and a 15-second horizon. Validation cross-entropy selected update 600. Diagnostic AUC was 0.603 at reset, 0.699 at step 20, 0.728 at step 40 and 0.805 across all decisions. Later scores condition on episodes still active.

Under uniform starts versus a half-uniform, half-highest-decile mixture within task, estimated failures per 10,000 steps rose from 2.34 to 2.91. The paired slot bootstrap interval for the difference was +0.014 to +1.158. Large gear accounted for most of the estimated increase. RJ45 changed from 3.39 to 3.40. See reset_yield53000.json and slot_interval53000.json. Training uses an adaptive reset distribution, uncapped outputs and a different horizon, so this calculation cannot establish the effect on training.

## First training segment

Compare initial-only guided resets, mid-episode splitting only and ordinary continuation. Each receives the same policy and optimizer, seed 66, 4,096 environments and 2,000 updates of 32 steps (262,144,000 total). Each runs on one 4090. Use validation8741 after training with the usual action cap. Count raw failures per 10,000 training steps by task, pooled and excluding large gear. A single seed gives a descriptive comparison.

The split arm ranks active unit-weight lanes within task before each rollout after the first. For each highest-decile lane, keep one of a pair from the bottom fifth uniformly with weight 2 and replace the other with a copy of the high-risk lane. Each descendant gets weight 0.5. Reset restores unit weight and original lane friction. Only one such intervention is allowed per lineage. The prior rollout has already computed returns. Both experimental arms use step weights for systematic PPO minibatch resampling. Adaptive reset statistics and normalization still see the changed population. Weight conservation does not guarantee unbiased training.

The same-action probe copied 250 pairs across five tasks. Maximum immediate state discrepancy was 1.91e-6, with identical friction arrays and successful material restoration. No first-step termination disagreed. Eight pairs had different termination timing over five steps on the final probe. Treat the simulator copy as approximate. A 36-update smoke run verified model_53036 after all contributing episodes closed without solver faults.

Run window_report.py --stable with guided, split and optionally ordinary logs in order.

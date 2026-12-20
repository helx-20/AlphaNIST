# Five-task comparison from model_53000

The baseline achieved 98.68% on validation8741. Treat the recent five-task average as a practical plateau. Further gains are possible.

## Frozen classifier

The checkpoint digest and three disjoint bank digests are in risk53000.json. Training, validation and diagnostics used 40,960, 20,480 and 20,480 episodes, with 604, 261 and 305 failures respectively. Collection used the evaluation action limit of 0.9 and a 15-second horizon. Validation cross-entropy selected update 600. Diagnostic AUC was 0.603 at reset, 0.699 at step 20, 0.728 at step 40 and 0.805 across all decisions. Later scores condition on episodes still active.

Under uniform starts versus a half-uniform, half-highest-decile mixture within task, estimated failures per 10,000 steps rose from 2.34 to 2.91. The paired slot bootstrap interval for the difference was +0.014 to +1.158. Large gear accounted for most of the estimated increase. RJ45 changed from 3.39 to 3.40. See reset_yield53000.json and slot_interval53000.json. Training uses an adaptive reset distribution, uncapped outputs and a different horizon, so this calculation cannot establish the effect on training.

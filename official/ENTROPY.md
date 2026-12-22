# The entropy bonus after value warm-up

**Withdrawn before training on 2026-12-22.** Neither the engineering check
nor the production run was launched. The original protocol below remains
as a record. Training resources went to the [original reward with zero
entropy coefficient](EXTENSION.md). There are no results from this arm.

## Question and protocol

Can removing the entropy bonus stabilize a policy trained on failure costs?
This comparison follows the [calibrated value warm-up](WARM.md). Its two arms
use ordinary PPO and **no risk resampling**. Any difference here measures a
change to the baseline configuration and cannot count as a sampling gain.

Use the same 53,000 actor, its optimizer state, and the same independently
qualified value model and fixed age correction. The release record has
SHA-256 `666e4304ceea7fdda8864dd37edfd707ce064ea6d078613a0cb69ee2d274193c`.
Each arm starts with a fresh critic optimizer. The actor still samples from
a Gaussian with trainable standard deviations. Both arms use the failure
cost of one for safety events and timeouts, zero otherwise, a 350-action
finite horizon, discount one, GAE parameter 0.9 and target KL 0.01. No time
penalty is added. The only intended algorithm change is the entropy
coefficient, from 0.006 to zero.

Keep worker seeds 66 and 67, identical catalogs, materials, initial assignments,
4,096 lanes per worker, 32 actions per update and 1,000 updates (262,144,000
actions per arm). Exclude the 36-update engineering check. The earlier
warm-start arm is the reference. Reuse the same frozen recordings and fitted
critic. Their cost is documented in the warm-up study. The two policy runs
can follow different trajectories from the first rollout.

### Scoring

Compare the final policies at the fixed budget, with stochastic actions on the
same 20,480 trials of validation8741. Each task contributes 4,096 trials. Count
clean assemblies by 375 actions with the 0.9 cap. Safety takes precedence over
a simultaneous assembly. Pure timeouts are counted separately. Verify common
starting slots, exact observations and no solver faults. Report the change in
mean success and a 95% paired interval using 5,000 resamples of initial slots
within task. Break down failures and report completion times on common successes.

Track arm and gripper standard deviations and uncapped actions exceeding the
evaluation limit over each 100-update window. Compare value loss and explained
variance against the PPO targets. Retain both real failure rates and value
estimates at fixed ages in evaluation. These diagnostics do not determine a
different checkpoint. Include comparisons with the starting policy, the
original-reward continuation and the direct switch without warm-up for context.
Each condition has one training run and all use the screening bank.

### Reproduction

Use the [warm-up release procedure](WARM.md), with an isolated target directory
named `warmZeroCheck` for the short check and `warmZeroControl` for production.
Pass `agent.algorithm.entropy_coef=0.0` to the training command. The
[release code](warm_policy.py) checks the coefficient before collecting
training actions. The [audit](warm_entropy.py) checks the saved agent and
environment configurations line by line, permitting only the entropy change
and the run-specific log directory.

    export CUDA_VISIBLE_DEVICES=""
    a=../AlphaNIST/official
    ./pyfast "$a/test_warm_entropy.py"
    ./pyfast "$a/failure_report.py" "$root/target20" warm-zero 36
    ./pyfast "$a/failure_report.py" "$root/target20" warm-zero 1000
    ./pyfast "$a/warm_entropy.py" "$root" train
    ./pyfast "$a/warm_entropy.py" "$root" evaluate >warmEntropy.json

Here `$root` is the official data folder. Evaluate once with value probes enabled.
The last command also requires the warm-up comparison and raw matched trials
from all five policies.

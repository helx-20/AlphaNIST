# What does a lower success rate say about reward?

**The combined full-loss policy succeeded less often and took longer to finish than ordinary continuation at 1,000 updates.** The discounted success component fell from 0.75020 to 0.73941. On trials both completed cleanly, the combined model took 2.79 more actions on average. The difference was 6.20 actions on RJ45. These results give no evidence of a trade of lower success for faster completions.

## Reconstructing the success component

The [matched validation](JOINT.md#held-out-results) uses a common catalog, stochastic actions, the 0.9 action cap and a 375-action horizon. Each policy is evaluated once per trial. The [reward audit](rewardCheck.json) reconstructs one component under the original training formula from each trial’s terminal flags and length. It gives zero to trials without an assembly flag and discounts a successful assembly on action T by 0.995^(T−1). A first-action assembly therefore contributes 1. The table averages this component over all trials, including failures. Durations use only clean successes.

| Model | Clean successes | Assembly with safety failure | Mean actions | RJ45 mean actions | Discounted assembly | RJ45 discounted assembly |
|---|---:|---:|---:|---:|---:|---:|
| Start at 53,000 | 20,209 | 0 | 62.72 | 93.90 | 0.74370 | 0.63448 |
| Ordinary | 20,191 | 1 | 60.42 | 91.56 | 0.75020 | 0.64057 |
| Full loss | 20,094 | 2 | 63.04 | 97.66 | 0.73941 | 0.61363 |
| Full loss 2k | 20,085 | 0 | 62.49 | 97.06 | 0.74082 | 0.61515 |
| Systematic draw | 20,072 | 1 | 63.57 | 97.73 | 0.73685 | 0.61416 |

Each checkpoint after the start received 1,000 updates except full loss 2k, which continues the same full-loss trajectory to 2,000 updates. Each row has 20,480 trials including 4,096 on RJ45. The assembly flag and the clean evaluation label differ on the simultaneous events shown above.

## Matched changes

Each pair compares the first model with the second. The two length columns condition on both models succeeding cleanly on the same trial. Positive means slower. The last column averages the change in discounted assembly over all trials. Intervals use 5,000 paired bootstrap resamples of initial slots within tasks, with equal task mass. They describe the fixed trained policies and omit training variation.

| Comparison | Both clean | Action change | RJ45 both clean | RJ45 action change | Discounted change |
|---|---:|---:|---:|---:|---:|
| Ordinary − Start at 53,000 | 19,960 | −2.31 [−2.77, −1.84] | 3,849 | −2.31 [−3.89, −0.72] | +0.00649 [+0.00469, +0.00840] |
| Full loss − Ordinary | 19,851 | +2.79 [+2.34, +3.25] | 3,775 | +6.20 [+4.65, +7.72] | −0.01079 [−0.01272, −0.00896] |
| Full loss 2k − Ordinary | 19,828 | +2.30 [+1.84, +2.76] | 3,772 | +5.92 [+4.36, +7.51] | −0.00938 [−0.01149, −0.00737] |
| Full loss 2k − Full loss | 19,761 | −0.53 [−1.00, −0.04] | 3,708 | −0.38 [−2.07, +1.37] | +0.00141 [−0.00071, +0.00337] |
| Systematic draw − Ordinary | 19,822 | +3.33 [+2.87, +3.81] | 3,780 | +6.63 [+5.10, +8.20] | −0.01334 [−0.01539, −0.01132] |
| Systematic draw − Full loss | 19,745 | +0.47 [−0.03, +0.95] | 3,712 | −0.05 [−1.70, +1.59] | −0.00256 [−0.00469, −0.00053] |

For full loss relative to ordinary, the discounted difference of −0.01079 consists of −0.00779 from changes in timing where both have the assembly flag, +0.00724 from newly assembled trials and −0.01024 from lost assemblies. This identity accounts for the entire observed difference in that component. It cannot identify why the policy changed.

## Which rewards were actually enabled?

The saved settings for the original continuations use 14 seconds (350 actions), uncapped actions, γ = 0.995, GAE λ = 0.9 and an entropy coefficient of 0.006. The latter affects PPO optimization. In the pinned Isaac Lab version, the manager multiplies each reward rate by the 0.04-second action interval.

| Term | Rate coefficient | Contribution |
|---|---:|---:|
| Assembly | +25 | +1 on meeting the geometric success condition |
| Action magnitude | −0.0001 | Clamped action L2 penalty |
| Action change | −0.0001 | Clamped action change L2 penalty |
| Joint effort | −0.0001 | Squared applied torques on the configured joint subset |
| Early termination | −0.01 | Abnormal termination outside a timeout |
| Solver fault handling | 1 | Clear that reward and invalidate the affected data |

The geometric condition can coincide with a safety failure. The original non-finite-horizon wrapper also passes timeouts to PPO for a value bootstrap. The validation runner discards the step rewards. Logs retain the terminal conditions and episode lengths, so the complete action and torque costs cannot be recovered. The table evaluates the success term under the validation protocol only.

## When does shifting terminal rewards change the gradient?

For identical terminal labels and γ = 1, the expected return is p for a success reward of +1 and p−1 for a failure cost of −1, where p is the probability of success. Both derivatives with respect to policy parameters equal ∇p. This statement assumes every episode ends with one of these labels and the remaining objective is unchanged.

For an actual PPO batch, let V′ = V − 1 at each live state, including bootstrap values. On a continuing transition the constant cancels between the current and next values. At termination the reward drops by one and the current value drops by one. Both cases preserve the temporal-difference residual and therefore every generalized advantage estimate. A lane replacement uses the pre-replacement bootstrap and needs the same shift there. Centering advantages alone cannot ensure this equality when λ < 1 and remaining episode lengths vary.

With γ < 1 the change at the start of an episode is −γ^(T−1). Policy-dependent durations can change its expectation. Shifting rewards while changing the discount, terminal treatment, auxiliary terms or critic initialization tests a different objective and training procedure. The [CPU check](test_terminal_shift.py) runs the installed PPO return calculation and checks a clipped policy gradient with and without the corresponding value shift, including a replaced trajectory.

## Reproduction

Run these commands with the pinned Python environment from the training directory. Set OFFICIAL to this source directory and BANK to the frozen validation8741 directory. The training logs, original checkpoints with saved settings and trial records stay on the simulation machine.

    python "$OFFICIAL/test_terminal_shift.py"
    python "$OFFICIAL/test_reward_check.py"
    python "$OFFICIAL/reward_check.py" "$BANK" "$OFFICIAL/jointComparison.json" > rewardCheck.json

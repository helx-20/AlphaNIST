# Combined reset sampling and recursive safety splits

## Held-out results

**At 1,000 updates, full loss used 146,273 distinct safety failures per pass against 49,439 for matched draw. Its validation success was 0.107 percentage points higher [−0.155, +0.375]. Both policies finished below ordinary training.**

Each model faced the same 20,480 stochastic trials, with 4,096 trials per task, seeds 8741–8748, a 15-second horizon and the 0.9 action cap. The [matched audit](jointComparison.json) checks checkpoint digests, the common initial assignments and disjoint training and validation catalogs. No solver faults were observed.

| Model | Large gear % | 16 mm peg % | 12 mm peg % | 8 mm rod % | RJ45 % | Successes | Mean | Safety | Timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Start at 53,000 | 98.78 | 99.05 | 99.39 | 99.39 | 96.78 | 20,209 | 98.677% | 206 | 65 |
| Ordinary | 98.14 | 99.07 | 99.49 | 99.37 | 96.88 | 20,191 | 98.589% | 247 | 42 |
| Full loss | 98.17 | 98.90 | 99.22 | 99.34 | 94.95 | 20,094 | 98.115% | 330 | 56 |
| Matched draw | 97.66 | 98.95 | 99.27 | 99.07 | 95.09 | 20,072 | 98.008% | 348 | 60 |
| Full loss 2k | 98.14 | 99.17 | 99.29 | 98.78 | 94.97 | 20,085 | 98.071% | 349 | 46 |

The first model in each row is compared with the second. The counts refer to changes in clean success on matched trials. Changes are in percentage points with 95% intervals from 5,000 paired resamples of initial slots within task. A positive change in safety failures or timeouts means more failures. Each arm has one training trajectory. These intervals only measure validation uncertainty conditional on those trajectories.

| Comparison | Gained | Lost | Success, pp | Safety failures, pp | Timeouts, pp |
|---|---:|---:|---:|---:|---:|
| Full loss vs Ordinary | 243 | 340 | −0.474 [−0.718, −0.233] | +0.405 [+0.184, +0.624] | +0.068 [−0.023, +0.162] |
| Matched draw vs Ordinary | 250 | 369 | −0.581 [−0.836, −0.321] | +0.493 [+0.261, +0.728] | +0.088 [−0.010, +0.186] |
| Matched draw vs Full loss | 327 | 349 | −0.107 [−0.375, +0.155] | +0.088 [−0.150, +0.332] | +0.020 [−0.086, +0.126] |
| Full loss 2k vs Full loss | 324 | 333 | −0.044 [−0.308, +0.209] | +0.093 [−0.147, +0.339] | −0.049 [−0.152, +0.052] |
| Full loss vs Start at 53,000 | 223 | 338 | −0.562 [−0.800, −0.327] | +0.605 [+0.388, +0.817] | −0.044 [−0.149, +0.064] |
| Matched draw vs Start at 53,000 | 227 | 364 | −0.669 [−0.917, −0.418] | +0.693 [+0.473, +0.918] | −0.024 [−0.137, +0.092] |
| Full loss 2k vs Start at 53,000 | 228 | 352 | −0.605 [−0.863, −0.370] | +0.698 [+0.478, +0.930] | −0.093 [−0.200, +0.014] |
| Full loss 2k vs Ordinary | 257 | 363 | −0.518 [−0.778, −0.263] | +0.498 [+0.262, +0.749] | +0.020 [−0.070, +0.111] |

Matched draw collected a similar number of safety failures to full loss. Full loss used nearly three times as many distinct safety failures and more than twice as many original starts with safety failures per pass. On validation, full loss gained 349 trials and lost 327 relative to matched draw. The interval spans zero. There is no clear advantage in task success from the extra coverage in these runs.

Matched draw lost 119 net successes relative to ordinary, including 73 on RJ45. For full loss relative to ordinary, RJ45 accounts for 79 of the 97 missing successes. It had 178 safety failures and 29 timeouts, compared with 106 and 22 for ordinary. The RJ45 success change was −1.929 percentage points [−2.806, −1.029]. Across all five tasks, 73 of the 83 additional safety failures were in actions 33–350. The overall change cannot be assigned to the loss reduction alone because reset sampling and branching also changed.

The second 1,000 updates continued the same run. Compared with the midpoint, 324 trials switched to success and 333 to failure. The net change was −9 successes, with 19 more safety failures and 10 fewer timeouts. RJ45 gained one success. The 8 mm rod lost 23 while the two peg tasks gained 14 in total. There was no clear recovery in the equal-task mean. Only the full-loss arm trained for 2,000 updates, using 524,288,000 simulator steps.

The [reward and duration audit](REWARD.md) also finds slower completion on joint successes and a smaller discounted success component for each combined policy than for ordinary continuation. The trial records omit the per-step penalties.

### When did held-out safety failures occur?

These descriptive counts use the first terminating action, indexed from the reset. The contact column counts safety cases with the simulator’s assembly contact force flag. Simultaneous flags contribute one failure. The last range covers the 25 evaluation actions beyond the training horizon.

| Model | 1 | 2–5 | 6–32 | 33–350 | 351–375 | All safety | With contact | Safety slots | Most in one slot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Start at 53,000 | 19 | 15 | 63 | 109 | 0 | 206 | 198 | 175 | 5 |
| Ordinary | 11 | 24 | 79 | 132 | 1 | 247 | 237 | 218 | 5 |
| Full loss | 11 | 32 | 81 | 205 | 1 | 330 | 322 | 293 | 5 |
| Matched draw | 13 | 36 | 100 | 199 | 0 | 348 | 340 | 305 | 6 |
| Full loss 2k | 14 | 26 | 97 | 212 | 0 | 349 | 341 | 299 | 6 |

The bank contains 7,474 visited initial slots across the five tasks. Omitting all evaluations of any one slot and recomputing the equal-task mean places the full-loss change versus ordinary between −0.489 and −0.455 percentage points. The corresponding range for matched draw minus full loss is −0.122 to −0.078 percentage points. These ranges describe sensitivity to a single slot. The paired bootstrap intervals above address uncertainty from resampling the full set of slots.

### Which RJ45 starts account for the difference?

Each entry gives **safety failures / timeouts** on the same trials. These groups use the simulator’s reset categories, which differ from the classifier’s high and other sets. This breakdown is descriptive.

| Initial category | Trials | Start | Ordinary | Full loss | Matched draw | Full loss 2k |
|---|---:|---:|---:|---:|---:|---:|
| Random | 980 | 15 / 13 | 27 / 8 | 46 / 10 | 46 / 15 | 54 / 15 |
| Assembled | 773 | 3 / 0 | 4 / 0 | 2 / 0 | 3 / 0 | 3 / 0 |
| Near assembled | 409 | 33 / 8 | 25 / 4 | 41 / 6 | 27 / 3 | 44 / 1 |
| Pick | 332 | 11 / 5 | 12 / 0 | 14 / 2 | 18 / 1 | 11 / 2 |
| Grasped near goal | 320 | 7 / 1 | 5 / 0 | 10 / 0 | 10 / 2 | 11 / 1 |
| Grasped | 388 | 7 / 0 | 10 / 0 | 21 / 0 | 12 / 1 | 13 / 3 |
| Near grasped | 894 | 18 / 11 | 23 / 10 | 44 / 11 | 49 / 14 | 39 / 9 |
| All | 4,096 | 94 / 38 | 106 / 22 | 178 / 29 | 165 / 36 | 175 / 31 |

After 1,000 updates, full loss had more safety failures than ordinary in six of the seven categories. Near-grasped, random and near-assembled starts together account for 56 of the net increase of 72 safety failures. These changes compare outcomes across trained policies. They do not isolate a training mechanism.

### Did more failures reach the learner?

Ordinary and full loss each use 262,144,000 simulated actions for 1,000 updates. Full loss combines safety-guided starts with recursive safety checks every eight actions. All 164,014 failure terminals reached the optimizer in every pass. Collapsing shared prefixes leaves 99,791 distinct starts with safety failures versus 67,669 in ordinary training. The count of initial slots yielding those failures fell from 11,344 to 10,249.

The matched draw run restarts at 53,000 with the same combined sampling settings and uses the previous weighted draw in place of loss weighting. It admits 49,439 of 147,503 safety terminals per pass across 48,764 starts. The earlier [32-step run](TARGET.md#matched-1000-update-results) used a different classifier, initial distribution and inspection schedule. The two matched runs had different outcomes even in the first rollout, before their first policy update.

See the [coverage and branch results](JOINT_RESULTS.md) for step budgets, coefficient concentration and the additional safety failures seen only on later copies. The [PPO implementation](COVERAGE.md) explains which quantities the learner weights.

## Pre-training decision

Use the safety output of the selected [equal-episode classifier](CAUSES.md), digest `426e2dbb`, for both decisions. It sees only the current observation. The actor remains stochastic and provides each action without candidate selection. Policy weights stay at update 53,000 throughout these checks.

| Predeclared condition | Observed | Decision |
|---|---:|---|
| [Top tenth at reset](resetProjection53.json) covers more than 20% of safety failures | 162 / 403 (40.20%) | Pass |
| [One check every eight actions](rank53.json) reaches at least half the safety failures in their last five actions | 298 / 588 (50.68%) | Pass, close to the threshold |
| Among reachable failures at least 20% rank in the top tenth | 108 / 298 (36.24%) | Pass |
| [Fresh copies](branchGate53.json) have at least twice the safety failure rate of uniform continuations | 788 / 173 = 4.55× | Pass |

The reset check uses the original ordinary cohort, a 15 s horizon and the 0.9 action cap. The live checks use the training horizon of 350 actions and no action cap. A second ordinary stream on the same diagnostic catalog produced 176 / 473 (37.21%) reset coverage. Its results did not enter the decision. The live ranking check uses actual clock times on an uninterrupted stream. Among **all** 588 live safety failures, the top group caught 108 (18.37%).

## Fresh continuations

On an ordinary stream with a new seed, warm up for 352 steps. At each of 96 subsequent inspections eight actions apart, take 20 tickets per task per arm without replacement and run two new continuations per ticket. Uniform tickets represent distinct active lanes within that inspection, including high scores. The two guided arms draw tickets for proposed **additional copies**. A source assigned 8 children contributes 7 tickets, so it may be selected several times. The arms share task and time, while source age, repeated starts and duration can differ. Every continuation, including those in the uniform arm, uses the same frame insertion routine. No solver fault was observed.

| Arm | Distinct source frames | Mean age | Safety failures / 19,200 | Within five actions | Timeouts | Continuation steps | Safety / 10k steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 9,600 | 47.17 | 173 (0.90%) | 17 | 242 | 903,957 | 1.914 |
| All-step safety | 7,572 | 41.60 | 744 (3.88%) | 99 | 881 | 1,642,952 | 4.528 |
| Equal-episode safety | 7,618 | 29.00 | 788 (4.10%) | 173 | 508 | 1,532,047 | 5.143 |

The equal-episode ratio of 4.55 has a 95% bootstrap interval of [3.70, 5.66] across twelve contiguous 64-step blocks and [3.45, 5.94] when resampling all observations for an initial slot together. The first five actions give 10.18× [5.83, 24.00] by block. Both resampling schemes use 5,000 draws. Blocks can share ongoing episodes and all results are conditional on the frozen actor and this catalog. The longer suffixes reduce the yield ratio to 2.69× per simulator step. These rates apply to the sampled copies before competition for lanes and repeated splits in training.

## Two layers of weighting

Let p assign one fifth of all starts to each task, then draw a slot uniformly within task. Let H give each task the same mass and distribute it over that task's highest-scoring tenth, sharing cutoff ties. Use q = (8p + H)/9, which gives that group about 20% of starts. At a reset draw slot i and attach r(i) = p(i)/q(i). The branch multiplier b begins at 1. Divide b among the children of each [recursive split](TREE.md), including the source. Only untreated lanes with b = 1 are eligible for the low pool. Match low pairs within task and **exactly equal r**. Remove one of each pair by a fair draw and retain the other with b = 2. A copied lane inherits its source's initial slot, clock and branch multiplier. Each child keeps its ancestor's r.

Both Σ b and Σ r b are checked before and after every split. The product, bounded above by 2.25, is the actual sampling weight. The 1/16 floor applies to b alone. The first moment argument assumes faithful trajectory continuation. Preserving total weight by construction does not validate the physics or guarantee an unbiased PPO update.

### Frozen cohorts

Enroll 8,192 starts per task as in the [fixed-start check](TARGET.md). Use the same seed stream within each comparison. Different proposals map the same draw index to potentially different slots. Keep discarded starts in the denominator with zero terminal mass.

| Stream | Arm | Safety / timeout terminals | Mean terminal mass | Weighted failure | Safety difference, pp | Timeout difference, pp |
|---|---|---:|---:|---:|---:|---:|
| First | Ordinary | 403 / 139 | 1 | 1.323% | — | — |
| [First](comboCalibration53.json) | Combined | 1,288 / 154 | 0.9987 | 1.263% | +0.076 [−0.076, +0.227] | −0.136 [−0.219, −0.052] |
| Second | Ordinary | 473 / 119 | 1 | 1.445% | — | — |
| [Second](comboRepeat53.json) | Combined | 1,373 / 165 | 0.9997 | 1.345% | −0.005 [−0.167, +0.157] | −0.095 [−0.172, −0.017] |

The overall changes were −0.060 pp [−0.232, +0.113] and −0.100 pp [−0.280, +0.080]. The approximate 95% intervals use differences by task and ticket with both sides of low pairs included together. They omit dependence through repeated slots and the shared simulator. The first comparison reused the original ordinary cohort on a 3090 with a combined cohort on a 4090. The second compared both arms on the same 4090. The timeout gap recurred, concentrated in RJ45 (−0.432 and −0.462 pp within that task). The clock read 375 on every pure timeout in both combined streams. This prompted the checks below.

### Isolating the timeout difference

The lower RJ45 timeout rate in the original pair of comparisons **did not recur** on [four new streams](freshJoint53.json). The earlier difference remains unexplained. Neither series establishes exact calibration.

First, [repeat both original draw and actor seeds](isolate53.json) in a shared simulator with a different run history. Track an independent birth tick inherited by each child. Check the episode clock against elapsed steps on every live lane, including copied ones. No lane ran past 375 steps. The table gives the **sum of timeout weights per 8,192 RJ45 starts**.

| Intervention | Seed 512500 | Seed 612500 |
|---|---:|---:|
| Original ordinary | 83.00 | 69.00 |
| Original combined | 47.59 | 31.15 |
| Reset proposal only | 71.37 | 54.75 |
| Proposal and scene refresh every eight steps | 48.24 | 40.49 |
| Proposal and write each active state back to itself | 59.25 | 62.37 |
| Uniform starts and safety splits | 71.56 | 68.38 |
| Repeat combined | 61.75 | 65.95 |

Initial observation hashes matched between the two combined runs per seed. Yet 42 and 34 of the first 2,560 lanes already differed in early termination time or outcome through action eight, before any split. The refresh comparison also had 49 and 36 such differences against the proposal alone. These runs cannot isolate a causal effect of refreshing or writing simulator state. In the pinned Isaac Lab revision, a reset writes the selected worlds and the forward call clears their solver history. The training configuration records `deterministic: false` and `deterministic_mode: not_guaranteed`. Identical initial observations do not ensure bitwise reproducibility.

Next, use one 4090, four prespecified new streams and both orders equally often. Each arm enrolls 163,840 starts in total. The two arms share a seed within each stream. The 95% intervals below use a paired t statistic across the four stream differences with three degrees of freedom. All changes are weighted combined minus ordinary per enrolled start.

| Measure | Mean change, pp | 95% interval, pp |
|---|---:|---:|
| Five-task failure | −0.023 | [−0.171, +0.126] |
| Five-task safety | −0.041 | [−0.143, +0.061] |
| Five-task timeout | +0.018 | [−0.049, +0.085] |
| RJ45 timeout | +0.121 | [−0.024, +0.266] |

RJ45 timeout masses were 67 → 67.49, 53 → 71.74, 59 → 68.59 and 55 → 65.74. All streams share the policy and the diagnostic catalog. The intervals describe stream variation only.

As a separate check, fix each slot's empirical timeout rate from the first two **ordinary** streams. For the 61,962 low pairs with both starts enrolled in the new comparisons, the mean of this proxy was 0.347% in discarded lanes and 0.360% in retained lanes. For the 13,585 RJ45 pairs, the means were 0.863% and 0.900%. The signed sum of discarded minus retained scores divided by the square root of the sum of squared differences was −0.60 overall and −0.55 for RJ45. These are descriptive balance checks on a noisy external proxy. They do not observe discarded futures.

## Training integration

The [36-update check](smokeJointLoss.json) starts at 53,000 on two workers with seeds 966 and 967. Each worker runs 4,096 environments for 32 actions per update. Of 143,985 starts including those still active, 20.02% used a high-scoring slot. The weighted share was 10.01%. All 9,437,184 transitions entered each PPO pass. No solver fault occurred.

Across 24,378 splits, 12,900 split a previous child again. The 2-, 4- and 8-way counts were 15,212, 6,209 and 2,957, creating 54,538 extra copies. A copy replaces a low-scoring lane. At a rollout boundary the previous batch has already bootstrapped the displaced lane from its own last observation. Inside a batch, at ticks 8, 16 or 24, add γV of that observation to its previous reward in learner storage and mark the previous transition done **before** inserting the copy. This prevents advantage estimates from using rewards from an unrelated trajectory. None of the 41,404 such cuts count as physical failures. The audit reconstructs the cuts from the split times.

| Same short budget | Failure terminals used per pass | Original resets represented | Initial slots represented | Safety terminals | Safety resets | Safety slots |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 2,549 | 2,549 | 1,833 | 2,222 | 2,222 | 1,649 |
| Combined, full loss | 5,122 | 3,189 | 1,523 | 4,579 | 2,926 | 1,410 |
| Recorded unused draw on combined data | 1,457 | 1,427 | 1,079 | 1,290 | 1,269 | 975 |

Full loss admitted more failed trajectories and original resets than ordinary. Fewer initial slots produced a failure. The unused draw illustrates how many of those transitions systematic sampling could miss in one run. The [coefficient audit](COVERAGE.md) gives safety counts of 1,182 for full loss, 1,035 for the unused draw and 2,222 for ordinary after grouping by original reset. The short check verifies the bookkeeping. Success rates require a separate held-out evaluation.

## Reproduction

Start from the pinned setup, ordinary and repeat cohorts in [TARGET.md](TARGET.md), and the rolling stream in [CAUSES.md](CAUSES.md). Define `a` as the code directory, `b` as the bulk directory ending in `balanced20`, and `gpu` as a free device. Use fresh output directories.

```bash
export MODEL="$(cat stable.path)" LANES=2560 FORK_ROLLING=1 FORK_SEED=512500 WARMUP=700 FORK_TICKS=640
unset FORK_TARGET_BASE NIST_BRANCH_CAUSE FORK_UNIFORM_REFERENCE FORK_MATCH_REFERENCE
CUDA_VISIBLE_DEVICES="$gpu" NIST_CAP=0 FORK_DIR="$b/branchGate53" \
  FORK_RANK_REFERENCE="$b/forkMain/panel.pt" ./pyfast "$a/fork_probe.py"
./pyfast "$a/branch_gate_report.py" "$b/branchGate53" >branchGate53.json
for name in comboCalibration53 comboRepeat53 isolate53 freshJoint53; do
  CUDA_VISIBLE_DEVICES="$gpu" NIST_CAP=0.9 FORK_DIR="$b/$name" \
    FORK_TARGET_REFERENCE="$b/forkMain/panel.pt" ./pyfast "$a/fork_probe.py"
  if [[ "$name" == freshJoint53 ]]; then
    ./pyfast "$a/fresh_joint.py" "$b/$name" >freshJoint53.json
  elif [[ "$name" == isolate53 ]]; then
    ./pyfast "$a/isolate_report.py" "$b/$name" >isolate53.json
  else
    ./pyfast "$a/combo_calibration.py" "$b/$name" >"$name.json"
  fi
done
python3 "$a/qualify_joint.py" . "$b/../rollouts/StableEqual20.pt"
```

After qualification, use the [two-worker launch](BALANCED.md) and [ordinary target references](TARGET.md). Denote the bulk target20 directory by `t`. Set `NIST_RISK_MODE=tree`, `NIST_COMBINED=1`, `NIST_BRANCH_CAUSE` to StableEqual20.pt, `NIST_RISK_PREFIX` to StableScale20 without its extension, `NIST_CONTINUE` to the same verified 53,000 start, `NIST_REWARD=five-official` and `NIST_CAP=0`. The binary probe still runs as an instrumentation check. Both sampling decisions use the equal-episode safety score. Unset `NIST_RJ40`.

| Training directory under t | Copy references from | Base seed | Updates | NIST_PPO_REDUCTION | Log stem |
|---|---|---:|---:|---|---|
| checkJoint | checkA | 966 | 36 | loss | smokeJointLossA |
| jointA | runA | 66 | 2,000 | loss | JointLossStableA |
| jointB | runA and jointA | 66 | 1,000 | draw | JointDrawStableA |

Start with new directories. Copy the two catalog and control files from each ordinary reference byte for byte. For jointB also copy both proposal files from jointA. Set `NIST_TARGET_DIR` to the selected directory and `NIST_SPLIT_AUDIT` to the prefix `tree-N` inside it, where N is the planned number of updates. Set `NIST_HALF=1` only for jointA. Its first 1,000 updates write separate ledgers under `half/` without resetting the optimizer, the environment or the counters. A checkpoint becomes eligible for evaluation after the solver check has cleared its outstanding trajectories.

Run these commands from the log directory. Use validation8741 with keys composed of the log stem, a hyphen and the verified update number for each production checkpoint. `joint_compare.py` reads the ordinary reference in `target20.json`. The [actor audit](COVERAGE.md#holding-observations-fixed) also uses the earlier 32-step result from that file.

```bash
./pyfast "$a/joint_report.py" smokeJointLossA.log "$t/checkJoint" 36 36 loss
./pyfast "$a/joint_report.py" JointLossStableA.log "$t/jointA" 2000 1000 loss
./pyfast "$a/joint_report.py" JointLossStableA.log "$t/jointA" 2000 2000 loss
./pyfast "$a/joint_report.py" JointDrawStableA.log "$t/jointB" 1000 1000 draw
./pyfast "$a/joint_compare.py" "$t/../validation8741" "$t" loss extended draw >jointComparison.json
./pyfast "$a/split_sources.py" "$t" jointComparison.json >jointTiers.json
```

For the first checkpoint alone, pass only `loss` to the comparison. Add `extended` when the second checkpoint is verified. The script checks that the full run begins with exactly the same failure records and per-update draw counts as the saved first half. Add `draw` last for the separate matched reduction. `split_sources.py` checks the hashes of the segment and coverage tables against this comparison.

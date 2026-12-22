# Longer training without the entropy bonus

## Protocol

We kept the original NIST reward. The [short study](SEARCH.md) compares
ordinary PPO with two ways of using safety splits. After observing the
ordinary and plain split results, but before scoring the third arm or any
additional checkpoint, we specified this longer comparison. It follows
the independent short replication, regardless of its result. The original
short selection and confirmation rules stand.

**Primary comparison for this extension.** Measure the change in five-task
mean clean success at 59,000 between the selected method and ordinary PPO.
Use the ordinary and selected 54,000 policies from the screening run on
workers 66/67, as recorded by the selection lock. Keep all parameters of
each policy, value network, running observation statistics, optimizer
moments and its own learning rate. Resume at 54,001. Continue each arm for
5,000 updates of 8,192 lanes times 32 actions. The added cost per arm is
1,310,720,000 actions and the total since 53,000 is 1,572,864,000.

* Retain entropy coefficient zero in both arms, trainable Gaussian scales,
  uncapped training, the official reward, discount 0.995, GAE parameter
  0.9, adaptive KL target 0.01, five epochs and four minibatches.
* Start fresh episodes on both arms with shared worker seeds 68/69 on
  the original 66/67 catalogs and materials. Check identical first
  assignments and initial observations. All running paths and random
  streams restart after 54,000, so this is a two-stage continuation.
  A separate 36-update engineering check on workers 974/975 with the same
  catalogs is excluded and cannot initialize either production run.
* Both policies use equal task probabilities and uniform starts within
  task. In the selected arm keep the frozen safety classifier, branch
  schedule, weight corrections and choice of return estimator locked in
  the first screen. The classifier continues to describe the 53,000
  policy. No policy actions are screened.
* Reuse the original 54,000 evaluations and score 55,000 to 59,000 at
  each thousand updates. Use validation8741, 20,480 matched trials at
  every point, with 4,096 trials per task, stochastic actions, factor 0.9
  and 375 actions. A safety event overrides assembly. Check that solver
  faults are absent. Report paired 95% intervals from 5,000 draws of
  observed initial slots within task, earlier endpoints, task results
  and differences to 53,000. Do not substitute a higher intermediate
  result for 59,000.
* Show all five new endpoints even if the two arms change order. Also
  compare the gap at 59,000 with the gap at 54,000 using the same slot
  draws. The initial comparison informed selection, so this change
  is descriptive. This extension reuses the screening data, has one
  training run per arm and cannot independently confirm a gain.

The [original longer runs with the entropy bonus](LONG.md) used a
different continuation schedule. The separate [failure-cost reward
study](WARM.md) ended with its completed results. We withdrew the further
[entropy change for that reward](ENTROPY.md) before it ran.

## Results

The final method completed 20,112 trials against 20,095 for ordinary PPO, a gain of 17 in 20,480 (+0.083 percentage points, paired 95% interval −0.179 to +0.359). Both trailed the starting model at 20,209. The gain was inconclusive.

![Matched zero-bonus training and paired differences](extensionCurve.png)

[中文图表](extensionCurveCN.png)

The selected method used limited safety splits with averaged branch returns. Both runs retained the original reward and kept the entropy coefficient at zero. The horizontal dashed line shows the starting success rate. The vertical line marks the restart after the first 1,000 updates. Each comparison uses the same 20,480 trials. Intervals cover evaluation sampling only.

| Update | Ordinary | Method | Only method | Only ordinary | Net | Difference in pp [95% interval] | Method vs start, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 54,000 | 98.828% | 98.975% | 194 | 164 | 30 | +0.146 [−0.044, +0.340] | +0.298 [+0.097, +0.491] |
| 55,000 | 98.877% | 98.989% | 181 | 158 | 23 | +0.112 [−0.079, +0.311] | +0.313 [+0.103, +0.519] |
| 56,000 | 98.804% | 98.818% | 194 | 191 | 3 | +0.015 [−0.196, +0.236] | +0.142 [−0.070, +0.363] |
| 57,000 | 98.618% | 98.662% | 238 | 229 | 9 | +0.044 [−0.181, +0.271] | −0.015 [−0.233, +0.200] |
| 58,000 | 98.442% | 98.252% | 248 | 287 | -39 | −0.190 [−0.429, +0.059] | −0.425 [−0.669, −0.176] |
| 59,000 | 98.120% | 98.203% | 321 | 304 | 17 | +0.083 [−0.179, +0.359] | −0.474 [−0.716, −0.227] |

### The fixed 59,000 comparison

| Contrast | Five tasks, pp [95% interval] | RJ45, pp [95% interval] | Other four, pp [95% interval] |
|---|---:|---:|---:|
| Method vs ordinary | +0.083 [−0.179, +0.359] | 0.000 [−0.731, +0.784] | +0.104 [−0.179, +0.381] |
| Method vs start | −0.474 [−0.716, −0.227] | +0.244 [−0.559, +1.009] | −0.653 [−0.899, −0.409] |
| Ordinary vs start | −0.557 [−0.824, −0.293] | +0.244 [−0.566, +1.038] | −0.757 [−1.014, −0.504] |
| Method vs its 54k policy | −0.771 [−0.993, −0.552] | −1.147 [−1.818, −0.484] | −0.677 [−0.915, −0.447] |
| Ordinary vs its 54k policy | −0.708 [−0.939, −0.480] | −0.952 [−1.626, −0.299] | −0.647 [−0.876, −0.414] |
| Change in gap since 54k | −0.063 [−0.375, +0.255] | −0.195 [−1.122, +0.801] | −0.031 [−0.353, +0.278] |

Both runs reached their highest measured success at 55,000. The method gained three successes and ordinary gained ten from 54,000 to 55,000. By 59,000 each run had lost ground on all five tasks relative to 54,000. The method led at five of six checkpoints, but all six paired intervals included zero and the observations share trajectories and an evaluation bank.

### Success rates by task

| Update | Run | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 | Pure timeout | Safety | Arm SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | Initial | 98.78% | 99.05% | 99.39% | 99.39% | 96.78% | 0.317% | 1.006% | 0.5159 |
| 54,000 | Ordinary | 97.92% | 99.17% | 99.51% | 99.56% | 97.97% | 0.283% | 0.889% | 0.3050 |
| 54,000 | Method | 98.32% | 99.49% | 99.34% | 99.56% | 98.17% | 0.259% | 0.767% | 0.3053 |
| 55,000 | Ordinary | 98.00% | 99.22% | 99.32% | 99.61% | 98.24% | 0.337% | 0.786% | 0.2520 |
| 55,000 | Method | 98.46% | 99.27% | 99.58% | 99.32% | 98.32% | 0.244% | 0.767% | 0.2492 |
| 56,000 | Ordinary | 97.92% | 99.24% | 99.41% | 99.54% | 97.90% | 0.439% | 0.757% | 0.2234 |
| 56,000 | Method | 98.14% | 99.15% | 99.32% | 99.39% | 98.10% | 0.405% | 0.776% | 0.2223 |
| 57,000 | Ordinary | 97.90% | 99.34% | 98.95% | 99.41% | 97.49% | 0.488% | 0.894% | 0.2040 |
| 57,000 | Method | 97.75% | 99.05% | 99.00% | 99.44% | 98.07% | 0.508% | 0.830% | 0.2026 |
| 58,000 | Ordinary | 97.63% | 99.05% | 98.97% | 99.34% | 97.22% | 0.679% | 0.879% | 0.1886 |
| 58,000 | Method | 97.22% | 98.83% | 98.80% | 99.17% | 97.24% | 0.811% | 0.938% | 0.1895 |
| 59,000 | Ordinary | 97.24% | 98.73% | 98.58% | 99.02% | 97.02% | 0.850% | 1.030% | 0.1773 |
| 59,000 | Method | 97.46% | 98.63% | 98.85% | 99.05% | 97.02% | 0.889% | 0.908% | 0.1777 |

Each task has 4,096 trials. Safety and pure timeout are shares of all 20,480 trials. Arm SD is the seven-joint mean standard deviation of the policy output.

### Differences within each task

| Update | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 | Other four, pp [95% interval] | RJ45, pp [95% interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| 54,000 | 16 | 13 | -7 | 0 | 8 | +0.134 [−0.056, +0.334] | +0.195 [−0.385, +0.770] |
| 55,000 | 19 | 2 | 11 | -12 | 3 | +0.122 [−0.073, +0.323] | +0.073 [−0.494, +0.641] |
| 56,000 | 9 | -4 | -4 | -6 | 8 | −0.031 [−0.252, +0.205] | +0.195 [−0.378, +0.798] |
| 57,000 | -6 | -12 | 2 | 1 | 24 | −0.092 [−0.322, +0.151] | +0.586 [−0.073, +1.237] |
| 58,000 | -17 | -9 | -7 | -7 | 1 | −0.244 [−0.495, +0.012] | +0.024 [−0.669, +0.757] |
| 59,000 | 9 | -4 | 11 | 1 | 0 | +0.104 [−0.179, +0.381] | 0.000 [−0.731, +0.784] |

Task columns count additional clean assemblies in 4,096 trials per task. The final columns show paired changes in percentage points. The four-task interval averages the non-RJ45 tasks within each paired draw.

### Failure types and completion speed

| Update | Safety, ordinary | Safety, method | Timeout, ordinary | Timeout, method | Net by 4 s | Net by 14 s | Both clean | Action change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 54,000 | 182 | 157 | 58 | 53 | 24 | 16 | 20,076 | 0.06 |
| 55,000 | 161 | 157 | 69 | 50 | -20 | 22 | 20,092 | 0.09 |
| 56,000 | 155 | 159 | 90 | 83 | -54 | 4 | 20,044 | 0.47 |
| 57,000 | 183 | 170 | 100 | 104 | -53 | 9 | 19,968 | 0.60 |
| 58,000 | 180 | 192 | 139 | 166 | -112 | -39 | 19,874 | 0.70 |
| 59,000 | 211 | 186 | 174 | 182 | -64 | 17 | 19,791 | 0.66 |

The two earlier deadlines are descriptive counts of extra clean successes. For trials where both policies assembled cleanly, action change is the method duration minus the ordinary duration. Each action takes 0.04 seconds.

From 54,000 to 59,000 ordinary PPO lost 145 successes, with 116 extra pure timeouts and 29 extra safety failures. The method lost 158, with 129 extra pure timeouts and 29 extra safety failures. At the final checkpoint the method had 25 fewer safety failures and eight more pure timeouts than ordinary PPO. It trailed by 64 successes at four seconds and led by 17 at the full deadline.

### Policy noise and clipping

| Update | Arm SD, ordinary | Arm SD, method | Above cap, ordinary | Above cap, method | Mean above cap, ordinary | Mean above cap, method |
|---|---:|---:|---:|---:|---:|---:|
| 54,000 | 0.3050 | 0.3053 | 16.39% | 16.70% | 15.29% | 15.54% |
| 55,000 | 0.2520 | 0.2492 | 17.95% | 18.52% | 17.44% | 17.98% |
| 56,000 | 0.2234 | 0.2223 | 18.95% | 19.51% | 18.71% | 19.30% |
| 57,000 | 0.2040 | 0.2026 | 19.52% | 20.78% | 19.39% | 20.70% |
| 58,000 | 0.1886 | 0.1895 | 19.78% | 19.94% | 19.70% | 19.87% |
| 59,000 | 0.1773 | 0.1777 | 19.32% | 19.65% | 19.27% | 19.57% |

SD averages the seven arm standard deviations. Above cap is the share of sampled action vectors with at least one joint above its evaluation limit in absolute value. Mean above cap tests the action mean alone on the states visited by that policy. These rates use all evaluation actions until the end of the first episode.

| Update | Expected, ordinary | Expected, method | At 53k SD, ordinary | At 53k SD, method | SD effect (pp), ordinary | SD effect (pp), method |
|---|---:|---:|---:|---:|---:|---:|
| 54,000 | 16.38% | 16.73% | 18.98% | 19.25% | −2.601 | −2.523 |
| 55,000 | 17.94% | 18.54% | 20.63% | 21.24% | −2.685 | −2.700 |
| 56,000 | 18.97% | 19.51% | 21.48% | 21.80% | −2.518 | −2.292 |
| 57,000 | 19.51% | 20.77% | 21.61% | 22.53% | −2.103 | −1.759 |
| 58,000 | 19.76% | 19.93% | 21.48% | 21.72% | −1.718 | −1.791 |
| 59,000 | 19.32% | 19.64% | 20.89% | 21.28% | −1.575 | −1.646 |

Expected integrates the Gaussian probability that any arm command exceeds the cap. The next columns retain each policy’s visited states and means but substitute the seven standard deviations from 53,000. The last two columns give expected minus substituted probability in percentage points. This calculation isolates a one-action change in scale. Differences between policies still include changes in visited states, and no alternative action is executed.

### Identical inputs for all checkpoints

We ran all actors on the same 9,600 [archived frames](extensionFixed.json) from the 53,000 policy, with 20 uniformly sampled active lanes per task and inspection time. They come from 7,979 episode starts and 4,512 initial slots. Each model uses its own observation normalization. The columns show the fraction above the cap with no noise and the probability of exceeding it after substituting the indicated means and standard deviations (SD) into a diagonal Gaussian.

| Update | Arm | Means alone above cap | Start SD, current means | Current SD, start means | Both current | Mean contribution, pp | SD contribution, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | Start | 7.84% | 8.56% | 8.56% | 8.56% | 0.000 | 0.000 |
| 54,000 | Ordinary | 14.05% | 17.98% | 7.97% | 15.36% | +8.405 | −1.606 |
| 54,000 | Method | 14.37% | 18.14% | 7.98% | 15.54% | +8.570 | −1.590 |
| 55,000 | Ordinary | 16.88% | 19.76% | 7.97% | 17.37% | +10.296 | −1.491 |
| 55,000 | Method | 17.15% | 20.17% | 7.97% | 17.64% | +10.641 | −1.561 |
| 56,000 | Ordinary | 18.90% | 21.18% | 7.94% | 19.10% | +11.886 | −1.344 |
| 56,000 | Method | 19.24% | 21.50% | 7.93% | 19.43% | +12.216 | −1.351 |
| 57,000 | Ordinary | 20.18% | 21.95% | 7.91% | 20.36% | +12.915 | −1.118 |
| 57,000 | Method | 21.69% | 23.14% | 7.90% | 21.79% | +14.235 | −1.004 |
| 58,000 | Ordinary | 21.18% | 22.57% | 7.88% | 21.30% | +13.717 | −0.977 |
| 58,000 | Method | 21.74% | 23.08% | 7.88% | 21.79% | +14.217 | −0.992 |
| 59,000 | Ordinary | 21.70% | 22.67% | 7.86% | 21.78% | +14.015 | −0.795 |
| 59,000 | Method | 22.41% | 23.29% | 7.85% | 22.36% | +14.616 | −0.820 |

The final columns allocate the change from 53,000 to means and SD by averaging each factor’s effect over both orders of substitution. The two columns sum to the total change before rounding. This [calculation](extension_fixed.py) holds observations fixed and runs no simulator actions. It cannot predict how changing a policy would affect future states or success.

On identical inputs, expected clipping rose from 8.56% at 53,000 to 21.78% for ordinary PPO and 22.36% for the method at 59,000. Changed means contributed +14.015 and +14.616 percentage points respectively. Smaller standard deviations partly offset those changes. The expected clipping rate was already higher at 55,000, when both models still improved over their 54,000 measurements.

### Which joint accounts for the drift?

Between 54,000 and 59,000 the number of fixed inputs with at least one out-of-range mean rose by 734 for ordinary PPO and 771 for the method. The increases for joint seven alone, with all six other means still inside the limits, were 707 and 687 respectively. Most of this growth occurred early in each episode. It was already apparent by 55,000, when clean success was at its highest measured level in both groups.

| Update | Group | Any | Only J7 | Any J1–6 | J3 | J7 | Positive J7 | Negative J7 | J7 on visited inputs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | Start | 753 | 1 | 752 | 587 | 1 | 1 | 0 | — |
| 54,000 | Ordinary | 1,349 | 203 | 1,146 | 776 | 262 | 202 | 60 | 2.06% |
| 54,000 | Method | 1,380 | 239 | 1,141 | 770 | 265 | 179 | 86 | 1.84% |
| 55,000 | Ordinary | 1,620 | 448 | 1,172 | 792 | 554 | 395 | 159 | 4.20% |
| 55,000 | Method | 1,646 | 455 | 1,191 | 806 | 532 | 342 | 190 | 3.91% |
| 56,000 | Ordinary | 1,814 | 598 | 1,216 | 797 | 726 | 514 | 212 | 5.69% |
| 56,000 | Method | 1,847 | 644 | 1,203 | 826 | 746 | 468 | 278 | 5.73% |
| 57,000 | Ordinary | 1,937 | 741 | 1,196 | 800 | 882 | 621 | 261 | 6.97% |
| 57,000 | Method | 2,082 | 851 | 1,231 | 840 | 989 | 629 | 360 | 7.65% |
| 58,000 | Ordinary | 2,033 | 838 | 1,195 | 804 | 996 | 716 | 280 | 7.99% |
| 58,000 | Method | 2,087 | 858 | 1,229 | 856 | 992 | 628 | 364 | 7.69% |
| 59,000 | Ordinary | 2,083 | 910 | 1,173 | 797 | 1,063 | 769 | 294 | 8.23% |
| 59,000 | Method | 2,151 | 926 | 1,225 | 869 | 1,066 | 706 | 360 | 8.14% |

The first seven numeric columns after the group count frames among the same 9,600 observations. “Only J7” and “Any J1–6” partition “Any”. J3 and J7 count each joint regardless of overlap. The last column uses the actual validation state distribution of each policy and counts means exceeding the joint seven limit in either direction. The starting validation record predates that counter.

| Group | Inputs | Ordinary, 54k | Ordinary, 59k | Method, 54k | Method, 59k | Extra timeouts, ordinary | Extra timeouts, method |
|---|---:|---:|---:|---:|---:|---:|---:|
| Large gear | 1,920 | 0.47% | 2.92% | 0.47% | 3.75% | 10 | 20 |
| 16 mm peg | 1,920 | 3.80% | 13.13% | 3.65% | 13.80% | 28 | 38 |
| 12 mm peg | 1,920 | 4.11% | 16.35% | 3.54% | 16.72% | 31 | 22 |
| 8 mm rod | 1,920 | 2.66% | 11.82% | 2.81% | 10.52% | 11 | 13 |
| RJ45 | 1,920 | 2.60% | 11.15% | 3.33% | 10.73% | 36 | 36 |
| 1–32 | 4,387 | 3.78% | 16.30% | 4.29% | 17.00% | — | — |
| 33–100 | 4,397 | 2.07% | 7.19% | 1.64% | 6.62% | — | — |
| 101–349 | 816 | 0.61% | 3.92% | 0.61% | 3.55% | — | — |
| All | 9,600 | 2.73% | 11.07% | 2.76% | 11.10% | 116 | 129 |

The middle four columns give the percentage of fixed inputs with an out-of-range joint seven mean. Each frame appears once in the five tasks and once in the three age groups. Age counts completed actions in the original trajectory. The timeout columns are separate changes in counts on the paired validation trials between the same two checkpoints. They cannot be assigned to an individual archived frame. The greatest increase in joint seven exceedance was on the 12 mm peg, while the greatest increase in pure timeouts occurred on RJ45 for ordinary PPO and on the 16 mm peg for the method. Neither a causal effect on timeouts nor a benefit of changing the limit follows from these diagnostics.

See the [joint-level records](jointLimits.json) and [replay code](joint_limits.py). Reproduce from the training directory with `./pyfast "$a/joint_limits.py" "$root"` after the curve and fixed-input audits.

### What entered training

| Training | Actions | Failures | Safety | Pure timeout | Failure roots | Loss ESS per root | Loss ESS per slot |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 1,572,864,000 | 286,778 | 183,370 | 103,408 | 286,778 | 286,778 | 1,203 |
| Method | 1,572,864,000 | 366,508 | 228,820 | 137,688 | 299,237 | 264,653 | 1,238 |

| Through update | Ordinary failures | Method failures | Ordinary safety | Method safety | Ordinary timeouts | Method timeouts |
|---|---:|---:|---:|---:|---:|---:|
| 54,000 | 49,575 | 60,691 | 38,426 | 45,802 | 11,149 | 14,889 |
| 55,000 | 38,948 | 49,287 | 27,791 | 34,861 | 11,157 | 14,426 |
| 56,000 | 40,559 | 52,133 | 27,453 | 34,795 | 13,106 | 17,338 |
| 57,000 | 44,512 | 58,933 | 27,981 | 37,539 | 16,531 | 21,394 |
| 58,000 | 52,367 | 67,543 | 30,284 | 38,124 | 22,083 | 29,419 |
| 59,000 | 60,817 | 77,921 | 31,435 | 37,699 | 29,382 | 40,222 |

The first table covers the full six thousand updates. The second table separates consecutive blocks of one thousand updates. Root counts are distinct draws with at least one failure. For effective sample size (ESS), sum the normalized PPO loss coefficients of failures by original draw or by initial slot before squaring. Restarting creates new draws, while the two slot catalogs stay fixed.

Branching collected 79,730 more failed terminals over the same action budget. They corresponded to 12,459 more original episode draws with a failure. The effective sample size from failure coefficients grouped by episode draw was lower for the method. These training measures describe the data distribution. The five-task evaluation above determines the comparison.

## Interpretation

The additional 5,000 updates provided no clear evidence of a widening advantage. The observed decrease in success accompanied smaller action standard deviations, a higher fraction of out-of-range means and more timeouts. Both runs restarted their environments and had no entropy bonus. This comparison cannot isolate the effect of any one change. The 55,000 measurements are descriptive. The scheduled 59,000 endpoint remains the primary comparison.

See the [locked selection](choice45.json), [short study and independent replication](SEARCH_RESULTS.md), [paired curve data](extensionCurve.json) and [training ledgers and checks](extensionTraining.json). The [source checks](extension_source.py) verify which model and optimizer were restored. The [training audit](extension_training.py) adds the segments and the [evaluation audit](extension_curve.py) compares matched outcomes.

Run these checks from the training log directory. The stamp is the SHA-256 of the first selection record. The raw state catalogs, models and worker ledgers stay on the training host.

    a=../AlphaNIST/official
    stamp=$(sha256sum "$a/choice45.json" | cut -d" " -f1)
    ./pyfast "$a/extension_training.py" "$root/target20" "$stamp" check > extensionCheck.json
    ./pyfast "$a/extension_training.py" "$root/target20" "$stamp" run > extensionTraining.json
    ./pyfast "$a/extension_curve.py" "$root" extensionTraining.json 6 > extensionCurve.json
    ./pyfast "$a/extension_fixed.py" "$root" extensionTraining.json > extensionFixed.json
    ./pyfast "$a/light_plot.py" extensionCurve.json extensionCurve.png

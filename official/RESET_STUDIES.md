# Sampling episode starts from delayed outcomes

The next three groups change how PPO draws an environment at reset. None changes a policy action. All groups use checkpoint 53,000, the original reward, no entropy bonus, uncapped training and 1,000 two-worker updates. Each worker collects 4,096 × 32 actions per update. The [primary comparison](SEARCH.md) is clean success averaged equally over the five tasks in 15 seconds under the 0.9 execution limit.

Each group uses workers 66 and 67 and the same 20,480 development trials. A 128-update run on workers 966 and 967 checks the implementation only. Rank candidates by their final net gain over the matching ordinary run, breaking ties in the order listed. A strictly positive first place qualifies for two paired trainings and four new evaluation banks. The banks start with the seed below and increment by 100. Compare only to the controls trained with the same seeds on the same host. Require a positive difference in both training pairs and a positive lower endpoint of the pooled paired 95% interval. This operational rule does not correct for testing several candidates and the intervals omit variation between training runs. See [results](SAMPLING.md) for completed screens and independent checks.

| Group | Ranking order for ties | Ordinary control on this host | New worker pairs | First new bank |
|---|---|---|---|---:|
| [Start type](prior_study.py) | cellvar, cell, variance, softcost | [20,240 successes](historyScreen.json) | 98/99 and 100/101 | 2458000 |
| [First observation](band_study.py) | bandweak, band, bandfirm, bandtotal | [20,254 successes](parallelStudy.json) | 102/103 and 104/105 | 2459000 |
| [Task allocation](mix_study.py) | jointcost, jointsoft, jointfail, bytask | [20,254 successes](parallelStudy.json) | 106/107 and 108/109 | 2460000 |

## Common target and history

Each worker has 8,192 training slots. The target mass of slot $i$ in task $t$ with $n_t$ slots is $p_i = 0.2/n_t$. The proposal starts at $p$ and retains half of it after each refresh. The other half depends on the past. The loss uses $p_i/q_i$ fixed at launch, at most two, with the usual normalization within worker and rollout. A change of proposal can still affect advantage standardization, observations, clipping and the optimizer.

The [history sampler](online_starts.py) accumulates launches in groups of 1,600 ticks and allows 350 more ticks before using outcomes, including timeouts. It decays the previous counts by $2^{-50/300}$ per refresh. Let $F,N,S$ be the counts of failures, starts and actions for one task. Its smoothed means are $(F+1)/(N+100)$ and $(S+640)/(N+10)$. With a parent mean $m$ and strength $b$, a child mean is $(x+bm)/(n+b)$ for its own sum $x$ over $n$ launches. These are empirical statistics of issued episodes. Call the resulting slot means $f_i$ and $L_i$.

## Start type and uncertainty

The [start type variants](slot_prior.py) use either task → slot or task → start type → slot, always with strength 32. The latter uses 35 combinations of task and starting condition. The adaptive part assigns 20% to each task and divides it among slots proportional to their scores.

| Method | Start type layer | Slot score |
|---|---|---|
| cellvar | yes | $\sqrt{f_i(1-f_i)/L_i}$ |
| cell | yes | $\sqrt{f_i/L_i}$ |
| variance | no | $\sqrt{f_i(1-f_i)/L_i}$ |
| softcost | yes | $\sqrt{f_i}/L_i^{1/4}$ |

The variance factor gives lower priority to slots where almost every launch fails. It is a hypothesis about policy learning. It need not minimize the variance of an importance-weighted estimate of failure frequency.

## First-observation risk groups

The [frozen classifier](risk_bands.py) reads each slot in the existing ordered catalog pass. It sees the 150 policy inputs and 48 three-dimensional points from the same frame. CPU inference uses the three-class model trained with 63 draws per episode. Each worker ranks slots separately within task and fixes groups for the entire run. Boundaries are the ceilings of 1%, 5%, 10%, 25% and 50% of task size, with lower slot ID first on ties. Save features, probabilities and membership for replay.

The three safety rankings use strengths 8, 32 and 128 from group to slot. The fourth uses the sum of safety and timeout probabilities and strength 32. All four pool 32 observations from task into group and use $\sqrt{f_i/L_i}$ within each task. The classifier defines membership only. The estimated failure rate includes both safety failures and timeouts.

## Changing task frequencies

The [joint proposal](joint_reset.py) uses the original task → slot estimate with strength 32. Let $s_i=\sqrt{f_i}/L_i^a$ with $a=1/2,1/4,0$, respectively. The fourth variant uses each task's simple mean of $\sqrt{f_i}$ as the common score for every slot in that task. Its task allocation matches the third variant for the same history. The proposal is

$$q_i=\tfrac12 p_i + \tfrac12 \frac{p_i s_i}{\sum_j p_j s_j}.$$

For the same observations $\sum_{i \in t} q_i (p_i/q_i) = 0.2$ for each task. The observed fraction of training steps can differ because episode durations differ.

## What historical replay can measure

We used the [start type replay](priorReplay66.json) and [joint replay](jointReplay66.json) on the same 259,663,668 observed actions from the original history run. Each of 40 worker and launch-period combinations has one scale factor across all tasks to match its total actions. The replay includes every launch with a full 350-action observation window. Raw counts and the effective number of failure weights are projections. They give no estimate of how well a retrained policy will perform.

| Rule | Estimated failures | Failure weight ESS | RJ45 starts | RJ45 steps | RJ45 weighted steps |
|---|---:|---:|---:|---:|---:|
| uniform | 46,165 | 46,165 | 19.98% | 29.57% | 29.57% |
| history | 80,273 | 56,086 | 19.98% | 29.78% | 29.57% |
| cellvar | 61,881 | 53,612 | 19.98% | 28.97% | 29.57% |
| cell | 79,422 | 54,970 | 19.98% | 28.93% | 29.57% |
| variance | 62,354 | 54,721 | 19.98% | 29.79% | 29.57% |
| softcost | 73,896 | 55,666 | 19.98% | 28.96% | 29.58% |
| jointcost | 93,044 | 57,920 | 21.65% | 32.76% | 29.57% |
| jointsoft | 81,158 | 58,317 | 23.17% | 34.44% | 29.57% |
| jointfail | 75,985 | 57,995 | 24.70% | 36.22% | 29.57% |
| bytask | 48,492 | 47,486 | 24.72% | 35.89% | 29.57% |

The [combined replay](jointReplayAll66.json) uses the same launch windows for every row. Weighted steps use the raw ratio at launch, before any PPO normalization. The effective sample size (ESS) column uses the ratio of squared summed failure weights to the sum of squared failure weights before rollout normalization.

## Measuring exposure on the actual rollout

[The step audit](task_exposure.py) joins each PPO action to its originating reset ticket. It checks the stored ratio at every step against the issued ratio, including episodes spanning a proposal refresh. The per-worker multiplier is the reciprocal of the mean ratio across the same 32 × 4,096 entries. We keep raw ratios and normalized loss coefficients separate.

For the [original history run](exposureHistory66.json), these are shares of the total across both workers. The fourth and fifth measures use the squared difference between the stored return target and the predicted value before any minibatch update. They do not include subsequent changes from value clipping or later PPO epochs.

| Task | Actions | Raw ratio | Loss coefficient | Squared residual | Weighted squared residual | Weighted absolute advantage |
|---|---:|---:|---:|---:|---:|---:|
| Large gear | 10.570% | 11.008% | 11.008% | 14.853% | 11.813% | 9.371% |
| Peg 16 mm | 20.198% | 20.204% | 20.204% | 18.216% | 18.966% | 19.664% |
| Peg 12 mm | 21.062% | 20.991% | 20.991% | 16.609% | 17.467% | 19.464% |
| Round peg 8 mm | 18.407% | 18.237% | 18.237% | 15.918% | 15.724% | 16.831% |
| RJ45 | 29.763% | 29.559% | 29.560% | 34.403% | 36.030% | 34.670% |

On the same worker rollouts, weighting the centering and scaling calculation would move the mean by 0.0054 standard deviations in absolute value on average. The mean ratio of weighted to unweighted standard deviations is 0.9422. The actual runs retain unweighted advantage standardization.

## Which failures should drive resets?

The [cause-specific study](tilt_study.py) separates safety failures through action five, safety failures after action five, and pure timeouts. A safety event at the horizon belongs to the second group. Each issued start contributes at most one event. The scores below only affect which slot to draw next. The loss keeps the original reward, paired starts, and importance ratio. The target assigns a fifth of starts to each task. The history branch of the proposal receives half the mass, with a half-life of 300 updates and smoothing equivalent to 32 starts. A slot receives positive probability even if none of its failures contribute to the score.

| Method in tie order | Events counted | Early safety | Later safety | Timeout | Failure ESS |
|---|---|---:|---:|---:|---:|
| Uniform reference | None | 5,689 | 29,220 | 11,255 | 46,165 |
| History reference | All three | 23,553 | 41,297 | 15,423 | 56,086 |
| hazards | Both safety groups | 25,461 | 42,682 | 11,122 | 52,658 |
| delays | Timeout | 5,996 | 30,608 | 21,833 | 48,100 |
| afterfive | Later safety and timeout | 6,436 | 44,137 | 15,851 | 53,857 |
| latehazard | Later safety | 6,548 | 45,910 | 11,249 | 50,556 |

These counts are projections over 259,663,668 simulator actions. The [replay](tilt_replay.py) recomputes each proposal from the same fully observed cohorts in the history run. Within each worker and issuance interval, reweight by the ratio of candidate to observed sampling probability, then match the same total action cost. The failure ESS uses squared target-to-proposal ratios on failure terminations. The table cannot predict how a changing policy would react.

Giving the remaining failure causes a quarter point produced a mean total variation distance of 1.09% to 3.70% between pairs of proposals, averaging the 38 noninitial updates of the two catalogs equally. Excluding them from the score raised this range to 1.84% to 9.56%. We chose this second set of four before training. For replication, the proposed first workers are 114 and 116, with four fresh evaluation catalogs starting at 2,462,000. The selection and confirmation rules remain unchanged.

[Raw window summaries](tiltReplay66.json) · [Proposal calculation](cause_tilt.py) · [Replay tests](test_cause_tilt.py)

## Would stratifying simultaneous resets help?

A stratified draw could largely stabilize the number of high-priority starts. Much of that reduction disappears for failure counts after applying the reset weights. We are giving this option lower priority for a training run. These results describe observed training records and contain no new policy evaluation.

The [replay](reset_noise.py) uses three completed history runs. On each worker, concatenate the five tasks and order the initial slots within each task by the proposal-to-target ratio $q_i/p_i$ at issue time. For a batch of $n$ resets, divide the cumulative probability into $n$ equal intervals. Draw independently within each interval and uniformly permute the assignments to the resetting environments. Each environment would then have the original marginal proposal. A high-probability slot can appear in several intervals. The initial simultaneous launch is unchanged.

Each percentage estimates the fraction of independent-draw **variance** removed for the sum of a quantity over the starts issued together. High priority means the top tenth of slots within each task by $q_i/p_i$. The last four columns use the raw launch weight $p_i/q_i$. Energy sums the squared standardized advantages within an episode. The signed column sums those advantages without squaring. Neither is a policy gradient.

| Worker seeds | Eligible starts | High priority | Failures | Weighted failures | Weighted actions | Weighted energy | Weighted signed sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| [66/67](resetNoise66.json) | 4,308,621 | 83.93% | 14.15% | 2.84% | 48.53% | 2.50% | 0.53% |
| [74/75](resetNoise74.json) | 4,298,728 | 83.78% | 11.81% | 2.33% | 48.05% | 2.40% | 0.55% |
| [76/77](resetNoise76.json) | 4,292,097 | 83.87% | 6.96% | 2.29% | 48.00% | 2.38% | 0.48% |

For each issue window we hold fixed the law, reset batch sizes and distribution of outcomes observed under that law. Windows begin with the first history update at tick 1,950. We include starts through tick 31,650, leaving the full 350 actions available. We reconstruct each original draw's relative position within its slot and use that position after sorting the intervals. Conditional on the slot, that position is uniform.

For $n$ resets under a fixed law and outcome distribution, let $a_j$ be the conditional mean in interval $j$, and let $a$ be their average. The independent-draw variance of the sum is $n$ times the individual variance. Stratification removes $\sum_j (a_j-a)^2$. We estimate the latter with the cross-product of the centered means in two random disjoint halves of the observed window. This avoids treating a noisy estimate squared as a noise-free mean squared. The estimates are pooled by summing the variances across the observed resets. Policy drift and dependence across time can affect them. The reports include an ordering by start type and a control with only task order.

The per-task reset counts also admit an exact calculation. With workers 66/67 and all 63,998 nonboundary reset times, the root mean square deviation from $n/5$ falls from 3.398 draws under independent sampling to 0.400 for the first and last tasks and 0.566 for the middle three. Each partial interval contributes its Bernoulli variance. These counts exclude trajectories continuing from earlier resets. Fresh draws would change episode lengths, future reset times and policy updates. A smaller conditional variance here does not establish a gain in final success.

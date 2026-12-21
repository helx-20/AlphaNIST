# Recursive risk-based branching

This arm changes the number of children and allows high-risk states to split again. The [main training comparison](TARGET.md) uses equally likely tasks and uniform starts within each task. A separate frozen-policy diagnostic retains the adaptive sampler from the [previous comparison](BALANCED.md). The primary measure is the number of raw failed terminal events per 262,144,000 simulator steps **before** PPO resampling. A second count merges multiple failed descendants of one split root to show how often raw failures share a prefix. Different roots can still start from the same slot.

## Rule at each rollout boundary

Run the frozen 819,200-episode classifier after the preceding rollout's advantage estimates are complete. Production ranks the safety output of a three-class model. The earlier integration runs and adaptive diagnostic used the binary failure score. Keep the inspection period at 32 actions and the whole-episode labels. The training comparison draws new starts using the evaluation task and slot probabilities from the very first reset. No candidate policy action is ranked. Each active lane starts with weight one at reset.

Within each worker and task, rank active lanes with age above zero and weight greater than 1/16 and at most 1. The requested number includes the continuing source lane. Threshold counts use integer floors.

| Rank in this pool | Total descendants | New copies |
|---|---:|---:|
| First 1% | 8 | 7 |
| Next 2% | 4 | 3 |
| Next 7% | 2 | 1 |

For a source of weight w, use the largest power of two no greater than the request and 16w, subject to available capacity. The highest scores get priority. For each new copy, take the next two lowest-scoring untouched unit-weight lanes outside the upper tenth. Randomly retain one of the two with probability 1/2 and set its weight to 2. Overwrite the other with the source. A retained low lane and a branch already at the weight floor run to completion. All other high descendants remain eligible at subsequent boundaries. Previously split branches are never discarded to make space.

For m descendants assign each weight w/m. A second four-way split of a 1/4 branch gives four branches of weight 1/16. This permits up to four generations if every split is binary, with at most 16 leaves per initial root. The low pair's mass stays at two and each member's expected mass stays at one. The split preserves total weight in each task at the decision. Resetting completed lanes, altering subsequent sampling statistics, and normalizing draws within each PPO rollout can change the empirical distribution later. The local mass check gives no guarantee of equality with a separate ordinary training trajectory.

## Audits

The six weight rows in `TREE_BUCKETS` are 1/16, 1/8, 1/4, 1/2, 1 and 2. Every 100 updates they give steps, completions and failed terminals by task, using the weights before each action. `SPLIT_TOTAL` and `SPLIT_FINAL` count **extra copies**, so the number of source decisions is smaller. `RISK_TRACE` uses the same optimizer accounting as the ordinary comparison.

Each worker writes one private segment table. A source, each extra copy and each low survivor get new segment IDs. A positive end code is twice the terminal tick plus a failure bit, a negative end code identifies the next split tick, and zero means still running at the cutoff. Parent links connect a split to the previous segment. The audit verifies tasks, elapsed time, score order, fan counts and inherited weights. It reconstructs the lifetime of every non-unit segment and reconciles all six buckets with the global training log. For each branching root, the weights of terminal and censored leaves must sum to one, including through further splits.

Each sidecar also stores compact per-slot counts on its own worker. These distinguish excess contact on the first action, contact through action five, all failures through action five, and all terminal failures. Age counts from the original episode reset, including after branching. The three slot groups are descendants, untouched unit-weight steps and retained low-score lanes. The audit cross-checks their totals by task against the independent weight buckets. Within the new comparison a slot ID can be compared across arms on the same worker, after checking catalog hashes. Each worker has its own catalog. A single slot can generate many distinct trajectories.

### Failure causes on related leaves

A per-segment safety flag distinguishes a safety failure at the horizon from a timeout without safety flags. On older short runs with no segment flag, the audit can recover the causes only if the number of failures before the horizon exactly matches the independent safety counter for both descendants and survivors. Otherwise it stops.

Within one branching root let S count safety failures and T count other timeouts. The number of additional failures after counting the first one is max(S − 1, 0) + max(T − 1, 0) + 1{S > 0 and T > 0}. This splits the extra count into repeated safety failures, repeated timeouts and one extra event for each root that exhibited both causes. Descendants can disagree on the outcome. Sharing an initial prefix does not imply identical behavior.

## Frozen adaptive comparison

The [three generation runs](harvest53.json) used the same policy at update 53,000, the old binary score, uncapped actions, a 350-action limit and an empty adaptive history. Each ran 2,560 lanes for 960 actions or 2,457,600 steps. No training or PPO draw occurred.

| Method | Completed | Raw failures | Safety | Per 10k steps | Failed roots | Failing slots | Largest single slot |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 33,017 | 2,400 | 2,187 | 9.77 | 2,400 | 130 | 570 |
| One split | 25,595 | 1,891 | 1,379 | 7.69 | 1,666 | 134 | 258 |
| Recursive | 23,578 | 3,617 | 1,656 | 14.72 | 1,535 | 124 | 1,235 |

The raw ratios to ordinary were 0.79× and 1.51×. Changing the count to one per failing root gives 0.69× and 0.64×. Capping the contribution of each initial slot at five failures gives 321, 359 and 366 events. Removing the five largest ordinary slots leaves 941, 1,439 and 2,212 failures. Those sensitivity checks retain the original simulation budgets. They show how strongly a few slots affect these single runs.

The three arms shared the same initial slots, material arrays, observation signature and RNG seeds. **They already diverged at action two**, before the first split was possible. Through action 32 the ordinary arm had 714 terminals, the one-split arm 699 and the recursive arm 704. Only 437 and 429 terminal records respectively agreed exactly with ordinary. The cause of the early divergence is unresolved. Later adaptive reset histories also differ. These counts describe three runs with matched initial conditions. They cannot isolate a causal effect of branching.

## Uniform-start training

The [1,000-update training run](TARGET.md#matched-1000-update-results) used the original all-step safety score at 32-action boundaries. It generated 1,035,876 additional copies from 618,446 splits. Of these events, 369,233 were the first split of a reset and 249,213 split descendants. Actual fan counts were 475,487 two-way, 110,081 four-way and 32,878 eight-way.

Of the 85,862 failed descendant trajectories, 48,393 ended in safety failures and 37,469 in timeouts. Grouping the descendants by reset left 31,984 roots with at least one safety failure and 13,813 with at least one timeout. Exactly 4,076 had both types. A total of 39,677 roots produced both failure and success. There were 1,008 roots with at least one branch still running at the training cutoff.

Ordinary and recursive training each used 262,144,000 steps. Recursive collection produced 1.675 times as many failure terminals, or 1.104 times as many different resets with failure. After the PPO draw, 58,776 such resets were represented versus 77,404 in ordinary training. The [joint experiment](JOINT.md) uses a different score and interval and tests keeping every row in the loss.

### Outcomes of new copies by source score

The [source audit](tierTree.json) distinguishes requested and actual numbers of children, including the source. Only **additional copies** enter the copy columns. A request of eight means the highest rank band within task at an inspection. Requests of four and two cover the next two bands. The table covers splits that created at least one copy. It cannot count requests denied completely. For a source with incoming branch weight b, the floor permits at most 16b children. The difference between the request and this limit accounts for all 175,528 missing copies among recorded events here.

| Split | Requested | Events | Actual 8 / 4 / 2 | New copies | Safety in five actions | Eligible copies | Subsequent safety | Subsequent timeout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First | 8 | 26,691 | 26,691 / 0 / 0 | 186,837 | 1,582 (0.85%) | 184,982 | 4.74% | 1.20% |
| First | 4 | 69,029 | 0 / 69,029 / 0 | 207,087 | 936 (0.45%) | 205,089 | 3.27% | 1.05% |
| First | 2 | 273,513 | 0 / 0 / 273,513 | 273,513 | 759 (0.28%) | 270,869 | 2.46% | 0.95% |
| Further | 8 | 30,556 | 6,187 / 9,566 / 14,803 | 86,810 | 548 (0.63%) | 86,151 | 6.80% | 5.87% |
| Further | 4 | 55,709 | 0 / 31,486 / 24,223 | 118,681 | 308 (0.26%) | 117,703 | 4.44% | 6.82% |
| Further | 2 | 162,948 | 0 / 0 / 162,948 | 162,948 | 272 (0.17%) | 161,718 | 2.83% | 8.48% |

The first five actions end before the next inspection. For longer follow-up, include an event only if its inspection tick plus 350 minus the episode's current age fits within the training budget. This accounts for the different amounts of follow-up available near the cutoff. For every new child, sum downstream safety or timeout leaf weights and divide by the child's initial branch weight. Later descendants together still represent one child. These fractions are averaged over eligible copies. Ancestor and descendant events can have overlapping futures. Adding their counts would overstate the number of distinct failures.

Across the two workers of this 32-step run, additional copies from first splits had a 3.35% safety rate and 1.05% timeout rate. At further splits these rates were 4.29% and 7.33%. The mean ages of the two sets of source frames were 19.5 and 78.8 actions. Repeated splitting selected older episodes with much more timeout risk. These conditional rates do not measure the causal benefit of another split.

A check that gives each eligible event equal weight compares its source with the average of its new children. Safety rates were 3.22% for sources and 3.19% for copies. Pooling copies directly gives 3.68% because the higher-ranked sources typically receive more copies. These figures describe one evolving policy and depend on the available lanes.

### Distinct paths in a combined run

The [combined experiment](JOINT.md) records both the split forest and a separate PPO ledger. To count the real paths without double counting a future, start one path on the original source and one on every extra copy. At each later split, continue the old path through its source child. Assign the new children their own paths. For each reset examine three sets in order.

1. The original path.
2. Additional paths created at its first split.
3. Additional paths created at any later split, including copies of copies.

Credit a reset to the first set that contains a safety failure. This is a fixed ordering by ancestry. A later copy can fail earlier in wall time than the source. The disjoint path durations include every simulated action after the first split exactly once. The mature cohort requires the original birth tick plus 350 to fit in the training budget, regardless of the observed outcomes.

A reused lane can hold another descendant. To match coverage, compare complete multisets within each worker using the birth tick, initial slot and all failed descendants' terminal ticks, branch multipliers and causes. For k roots admitted to PPO among N with the same signature, a subset of m can have between max(0, k + m − N) and min(k, m) represented. Report both bounds when they differ. A represented reset has at least one safety failure in the draw, possibly on another path from the same reset. The all-row loss represents every observed failure.

This accounting describes observations within a run. Suppressing copies would free lanes for other starts and could change subsequent actions and policy updates. The data do not estimate the outcome of that intervention.

## Reproduction

Use [the target-distribution settings](TARGET.md) with `NIST_RISK_MODE=tree`, `NIST_BRANCH_CAUSE` pointing to StableCause20.pt and a fresh `NIST_SPLIT_AUDIT` prefix ending in `tree-1000` inside the shared training directory. Run `test_tree_split.py` and `test_tree_report.py` for CPU checks. For a 36-update smoke test use a separate directory and prefix ending in `tree-36` and seed 966. Inspect that run with `tree_report.py LOG PREFIX 1152`. It checks the segment tables before a full 100-update window is available. Production uses seed 66, 1,000 updates and the usual 20,480-episode paired validation.

After the training audit, run `split_sources.py TARGET20_DIR target20.json` for the 32-step source table. To analyze the combined runs use the full `joint_compare.py` result as the second argument. The script validates the file digests, terminal accounting and event counts. Run `test_split_sources.py` to check the weighted recursion against independent leaf-to-root walks. Use `test_split_paths.py` for source continuity, lane reuse, ties and truncated horizons.

For the separate adaptive diagnostic, set `FORK_MATCH_REFERENCE` to the original adaptive replay panel and `FORK_ROLLING=1`. Reuse the replay settings from [BALANCED.md](BALANCED.md), with a new output directory ending in `balanced20/harvest53`. The panel is used only for catalog and physical-parameter matching. Each generation arm runs 960 steps per lane starting with an empty reset history. Run `harvest_report.py OUTPUT_DIR` for the comparison.

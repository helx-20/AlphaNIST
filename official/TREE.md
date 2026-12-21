# Recursive risk-based branching

This arm changes the number of children and allows high-risk states to split again. Compare it with the [balanced control and single-split arm](BALANCED.md). The primary measure is the number of raw failed terminal events per 262,144,000 simulator steps **before** PPO resampling. A second count merges multiple failed descendants of one split root to show how often raw failures share a prefix. Different roots can still start from the same slot.

## Rule at each rollout boundary

Run the frozen 819,200-episode classifier after the preceding rollout's advantage estimates are complete. Keep the inspection period at 32 actions, the ordinary upstream five-task reset sampler, and the whole-episode labels. No candidate policy action is ranked. Each active lane starts with weight one at reset.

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

Each sidecar also stores compact per-slot counts on its own worker. These distinguish excess contact on the first action, contact through action five, all failures through action five, and all terminal failures. Age counts from the original episode reset, including after branching. The three slot groups are descendants, untouched unit-weight steps and retained low-score lanes. The audit cross-checks their totals by task against the independent weight buckets. Slot IDs are meaningful only within one arm and worker. A single slot can generate many distinct trajectories.

## Reproduction

Use the dual training settings in [BALANCED.md](BALANCED.md) with `NIST_RISK_MODE=tree` and a fresh `NIST_SPLIT_AUDIT` prefix ending in `balanced20/tree-1000`. Run `test_tree_split.py` and `test_tree_report.py` for CPU checks. For a 36-update smoke test use a separate prefix ending in `tree-36` and seed 966. Inspect that run with `tree_report.py LOG PREFIX 1152`. This checks the segment tables before a full 100-update window is available. For production use seed 66, 1,000 updates and the usual 20,480-slot paired validation. Run `balanced_report.py VALIDATION_DIR control split tree` after validation. An additional guided arm can be included as the last argument.

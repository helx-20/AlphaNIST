# 400k state-only collection

Add 32 rounds × 20 tasks × 5 families × 121 episodes to the existing
12,800 training episodes. Round 32 is a fresh 20 × 5 × 200 diagnostic set.
Keep the prior 3,200 diagnostic episodes out of both sets. No action tilting,
splitting, additional disturbances, or policy updates. Use the pinned it12500
baseline and first-terminal safety/timeout vs success label on every live step.

Shard index = round × 20 + task index in all20. Reset namespace scale400_v1_ROUND
plus task, split, family and logical worker (28 streams per family regardless of
physical worker count). Each shard uses one fresh Torch RNG seed 61000000+index.
Each pre-action observation is stored as 171 float32 values in KEYS order,
including the full 150-dimensional history. No negative thinning at collection.
The first batch checks bitwise CPU point reconstruction, every batch in smoke mode.
The episode and tick columns are int16, promote before multiplying.

From repo root with assets, two matching plugins, and weights in place:
1. Under env.sh (MuJoCo 3.12.0) run `python scale_collect.py bank INDEX shards`.
2. Under env317.sh (MuJoCo 3.17.0) run `python scale_collect.py roll INDEX shards`.
3. Set SLURM_CPUS_PER_TASK for physical parallelism. Use distinct indices
   per active worker. Append smoke to both commands for a separate 10-row check.
4. For Slurm, scale_job.sh uses a site-staged Python runtime (layout in
   scale_runtime.sh, not included). Compare smoke runs before bulk submission.
5. After bringing all shard directories together run `python scale_audit.py`
   under env317.sh. --partial only checks finished shards and writes no manifest.
   State uniqueness is per task, excluding simulator time and rounding to 9 decimals.
   Preserve the same shard layout on restart. Only reuse outputs from this version.

## Fixed classifier comparison

After a full audit, under env317.sh run scale_fit.py and then scale_interval.py.
Use the identical 20k diagnostic set for 12,800 and 400,000 training episodes,
three paired seeds, 20 epochs, batch 256, all failure steps and a fresh 1% of
success steps each epoch. The larger dataset gets more optimizer updates.
Compare AUC on all steps, first steps, post-initial steps with >10 remaining
(including current), and last ten. This measures discrimination, not policy gain.
GPU reconstruction uses float32 (allow CPU/GPU rounding). Compute normalization
over all training steps before thinning. Never select thresholds on the diagnostic set.
The approximate normal interval on the mean paired AUC difference uses
episode-level influence sums with 100 fixed task/family strata. It conditions
on the fitted models and assumes independent episodes within each stratum.

If data transfer is slow, stage the original training data and all 660 shards
together on the cluster and use scale_train.sh. The portable runtime hides GPUs,
so both sizes run on CPU. Full audit is required before fitting. Device-specific
floating-point results may differ. Never combine the two devices across arms.

## Frozen evaluation results

The 660 new shards passed scale_audit.py. Together with 12,800 earlier
training episodes this gives 400,000 episodes (4,792 failures, 19,779,153 steps).
The independent diagnostic set has 20,000 episodes (288 failures, 990,709
steps). The simulation logs contained numerical warnings (5 local, 43 cluster
warning lines). All saved features passed the finiteness checks. The warnings
cannot be mapped to individual outcomes from these logs, and their effect is
unknown. No episodes were removed based on warning or outcome.

Both models used CPU training on the same node. Results are three-seed means.
SD is the sample standard deviation of the three paired AUC differences.
Intervals reflect diagnostic sampling conditional on the fitted models.

| Steps | 12,800 | 400,000 | Difference | SD | Approx. 95% interval |
|---|---:|---:|---:|---:|---:|
| All | 0.8165 | 0.9165 | +0.1000 | 0.0093 | [0.0604, 0.1397] |
| Initial | 0.5972 | 0.6746 | +0.0774 | 0.0096 | [0.0485, 0.1063] |
| After initial, >10 left | 0.8195 | 0.9221 | +0.1026 | 0.0118 | [0.0594, 0.1458] |
| Final 10 | 0.7978 | 0.9317 | +0.1339 | 0.0076 | [0.1102, 0.1576] |

All-step AUC weights longer episodes more. A ranking improvement need not
imply well-calibrated probabilities or better splitting efficiency. No policy
weights were updated. The two training sizes differ in the number of optimizer
steps. See scale_manifest.json, scale_results.json and scale_interval.json.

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

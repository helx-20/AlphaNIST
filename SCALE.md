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

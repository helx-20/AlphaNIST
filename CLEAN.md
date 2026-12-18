# Whole-episode numerical exclusions in the historical MuJoCo replica

Reran 840,000 starts with the original frozen uncapped policy. The archived three-way outcomes matched before exclusion. Discarded every unstable episode, including the full prefix, before computing features, normalization, labels, stop criteria and diagnostic metrics. Overspeed alone remains a failure. The 1,380 shard audit checked bank hashes, distinct start keys within task, valid episode remapping and finite complete step coverage.

|Split|Discarded|Retained|Valid failures|Steps|
|---|---:|---:|---:|---:|
|Train|73|799927|9626|39586068|
|Validation|1|19999|241|988637|
|Diagnostic|1|19999|287|990411|

Criticality classifier AUC on the same filtered diagnostic set, averaged over seeds 731–733. The smaller bank is nested. Selection uses the best validation cross-entropy within each run with six epochs patience at 0.1% relative progress.

|Metric|399958 episodes|799927 episodes|Paired change, conditional 95% interval|
|---|---:|---:|---|
|All steps|0.92904|0.93386|+0.00483 [0.00131, 0.00834]|
|Episode weighted equally|0.84925|0.85647|+0.00722 [0.00149, 0.01295]|
|Initial step|0.67036|0.69048|+0.02011 [0.00672, 0.03351]|

Intervals reflect held-out episode variability within strata conditional on the fitted models. These results measure discrimination in the independent replica only. They do not measure control success in official Isaac Lab. See clean_manifest.json and clean_results.json. Earlier unfiltered results remain historical.

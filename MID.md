# Does adding mid-episode splitting collect more failures?

Historical MuJoCo replica, frozen unbounded-output baseline. Both arms use the same reset tables and reset draws (20% uniform + 80% softmax of 3 times the 800k seed 731 validation-selected score within task). The classifier predates the numerical exclusion rule. mid_report.py checks the draw tables and omits entire nonfinite/unstable completions from counts. Consumed simulation steps remain charged. Only the second arm also permits splitting after reset.

|3,840,000 steps each|Valid completed|Overspeed|Timeout|Failed|Excluded|Failures/10k steps|
|---|---:|---:|---:|---:|---:|---:|
|Reset only|73477|1017|28|1045|5|2.721|
|Reset + mid|55515|1220|123|1343|9|3.497|

Four paired repetitions (250/348, 230/337, 272/350, 293/308) yielded 298 more failures (+28.5%). Paired bootstrap within tasks gives +0.776 [0.549, 1.000] per 10k steps. Counting one failed descendant per start gives 1045 vs 1210. Distinct task/bank rows with failures were 892 vs 1010. There were 40852 splits in 240000 group ticks. Raw counts include correlated descendants. The 375-tick window censors late starts. No nominal failure probability or policy improvement is inferred. See mid_valid.json and mid_strength.json.

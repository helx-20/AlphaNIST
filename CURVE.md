# Frozen baseline, validation-stopped risk prediction

Three training seeds per nested size. Use loss_job.sh indices 0–11 after valid_audit.py, then curve_report.sh. Each epoch uses all failed steps and a fresh 1% sample of successful steps. Hold out 20,000 separate validation episodes for cross-entropy with weights 1 and .01 respectively. Stop after six epochs without a cumulative relative improvement over 0.1%, retaining the absolute minimum. Natural CE after prior adjustment is diagnostic only. This compares data budgets with varying optimizer work.

| Episodes | Best epochs | Mean validation CE | All-step AUC | Episode-balanced | Safety vs success | Timeout vs success |
|---:|---|---:|---:|---:|---:|---:|
|49100|2/4/5|.3522|.8863|.8026|.7365|.9224|
|97500|5/3/2|.3262|.9062|.8241|.7602|.9414|
|194300|3/4/6|.3136|.9197|.8408|.7742|.9547|
|400000|7/6/5|.2881|.9307|.8443|.7729|.9688|

The same 20k development diagnostic bank is used across sizes. Conditional on fitted models, stratified episode-clustered 95% intervals for the final AUC increment are [.0048,.0173] all steps, [-.0033,.0104] episode-balanced and [-.0096,.0071] safety. Long timeouts contribute disproportionately. Within task and reset family, mean tick-20 AUC rose from .645 to .662. No policy was updated. See curve_results.json for histories, paired differences and fixed-tick comparisons.

## Extension to 800,000 episodes

The additional 660 shards (indices 680–1339) passed the per-task
reset deduplication, hash and label audit. They add 400,000 episodes,
19,815,004 steps and 4,907 failures. Combined training data: 39,594,157
steps, including 821,510 positive steps from 9,699 failed episodes.
Validation and diagnostic banks are unchanged. All 12 prior rows matched
the original report exactly. See extra_manifest.json and extended_results.json.

| Metric | 400k | 800k | Paired change, conditional 95% interval |
|---|---:|---:|---:|
| Validation CE | .28811 | .28039 | |
| All-step AUC | .93074 | .93349 | +.00275 [−.00132, .00682] |
| Episode-balanced AUC | .84429 | .85535 | +.01106 [.00455, .01757] |
| Safety vs success AUC | .77288 | .78310 | +.01022 [.00292, .01752] |
| Timeout vs success AUC | .96876 | .96971 | +.00095 [−.00376, .00566] |
| Initial state AUC | .67591 | .69017 | +.01426 [−.00011, .02862] |
| Within-cell AUC, tick 10 | .6244 | .6215 | |
| Within-cell AUC, tick 20 | .6617 | .6863 | |
| Within-cell AUC, tick 40 | .8173 | .8159 | |

Seeds 731/732/733 selected epochs 9/8/8 and stopped at 15/14/14.
Updates to selection were 42,511/37,806/37,803 versus 16,297/13,983/11,657
at 400k. Differences include optimization work and normalization changes.
Within-cell AUC weights comparable pairs within task and reset family among
survivors. Intervals use the same diagnostic episodes across sizes and
seeds, conditional on trained models, without multiple-comparison correction.
The safety and episode-balanced gains hold across all three seeds.
Check actual sampling yield before extrapolating further. No policy updates.

Initial within-cell AUC averaged .5649 at 400k and .5780 at 800k.
Of 100 cells, 83 contained both outcomes (56,122 comparable pairs).
Per-seed changes were +.0041, +.0262 and +.0092. This exploratory
comparison uses curve_initial.py and curve_initial.json, with checks
against pooled initial AUC and all tick-10 metrics. The pooled interval
above does not apply to within-cell AUC.

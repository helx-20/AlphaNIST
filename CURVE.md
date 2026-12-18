# Frozen baseline, validation-stopped risk prediction

Three training seeds per nested size. Use loss_job.sh indices 0–11 after valid_audit.py, then curve_report.sh. Each epoch uses all failed steps and a fresh 1% sample of successful steps. Hold out 20,000 separate validation episodes for cross-entropy with weights 1 and .01 respectively. Stop after six epochs without a cumulative relative improvement over 0.1%, retaining the absolute minimum. Natural CE after prior adjustment is diagnostic only. This compares data budgets with varying optimizer work.

| Episodes | Best epochs | Mean validation CE | All-step AUC | Episode-balanced | Safety vs success | Timeout vs success |
|---:|---|---:|---:|---:|---:|---:|
|49100|2/4/5|.3522|.8863|.8026|.7365|.9224|
|97500|5/3/2|.3262|.9062|.8241|.7602|.9414|
|194300|3/4/6|.3136|.9197|.8408|.7742|.9547|
|400000|7/6/5|.2881|.9307|.8443|.7729|.9688|

The same 20k development diagnostic bank is used across sizes. Conditional on fitted models, stratified episode-clustered 95% intervals for the final AUC increment are [.0048,.0173] all steps, [-.0033,.0104] episode-balanced and [-.0096,.0071] safety. Long timeouts contribute disproportionately. Within task and reset family, mean tick-20 AUC rose from .645 to .662. No policy was updated. See curve_results.json for histories, paired differences and fixed-tick comparisons.

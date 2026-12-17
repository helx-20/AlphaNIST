# Environment-only criticality

Use WARM.md through base317.sh and run bash steps_collect.sh before either comparison. Source env317.sh in each shell. The original control policy determines every action, with the same action sampling code as uniform PPO. No mid-episode reset, candidate actions, action filtering, or added disturbances. Evaluation uses the intact trained policy in each environment. The earlier action experiments in STEP.md are separate exploratory runs.

* Reset-only reference: python warm.py risk_iw --threads 22 then bash collect.sh risk_iw eval. [Results](reset_only.json) compare the final model to the frozen reference.
* Main experiment: bash state_run.sh. Every pre-action observation in the frozen training bank receives the episode's first terminal outcome. Only point features and five proprioception frames enter the predictor. Previous commands in proprioception are observed history. No candidate or current action is included. At reset only the first observation is scored. Its history is the repeated initial frame.
* Train five classifiers, excluding every step from the held-out fifth of episodes. Assemble the 6,400 out-of-fold first-frame scores into a single fixed proposal. Use the training probability C before correcting for negative subsampling. Set q = 0.2/6400 + 0.8 softmax(3 C) across the existing environment entries. The inherited reset network is superseded before the first draw. PPO uses 1/(6400 q) stored at reset, including terminal steps. Batch weight normalization, clipping and unweighted running observation statistics limit claims about exact gradient correction. No new environment parameters are introduced.
* A sixth classifier trained on every training episode produces the held-out first-frame diagnostic only. [Metrics](state_metrics.json) include the theoretical reset ESS fraction N² / sum(1/q), recomputed directly from the saved q. The original console output for that diagnostic used an incorrect denominator. Sampling and weights were unaffected.
* For controls, run python warm.py uniform --threads 22 and python warm.py beta --threads 22, then bash collect.sh uniform eval and bash collect.sh beta eval. After all arms finish run python compare_step.py. All arms restore the same checkpoint and receive 327,680 training transitions. Beta changes reset sampling without importance correction.

Run python audit_reset.py after the first saved sampler checkpoint. [Audit](reset_audit.json) checks that the active proposal is the saved out-of-fold proposal, entry weights recover the uniform finite training bank in expectation and the 100 task/family cell masses match the evaluation design. It does not equate the individual training and evaluation states. Friction remains fixed at the original values.

The first-frame audit independently resets all training entries and checks exact proprioception and label alignment. Under q the original 83 failed rows account for 1.874% of draws versus 1.297% under uniform sampling (1.445x). Each row had one frozen rollout. This is a retrospective label diagnostic, not an estimate of the changing PPO policy failure rate.

Run python compare_step.py --state-only for the [paired environment results](environment_results.json). Run python failure_sources.py to audit [training failures by reset](failure_sources.json). Both risk arms retained their full per-entry histories. Subtract the initial frozen outcome before counting new failures. The Beta history wraps on some entries, so this last audit excludes Beta.

## Results for one continuation seed

There was no clear gain over uniform continuation at this budget. In the 3,200 paired trials the state-only policy recovered 26 uniform failures and lost 31 uniform successes (net −5, exact two-sided McNemar p = 0.597, unadjusted). Each continuation started from the same 12,500-iteration checkpoint and used 327,680 transitions.

| Policy | Test failures | Repaired / regressed vs frozen | Training failures / completed | Distinct training resets |
|---|---:|---:|---:|---:|
| Frozen | 39 | — | — | — |
| Uniform | 41 | 23 / 25 | 80 / 6,719 | 4,189 |
| Beta | 47 | 20 / 28 | 142 / 5,386 | 1,459 |
| Reset-only risk | 41 | 23 / 25 | 100 / 5,359 | 2,745 |
| State-only risk | 46 | 19 / 26 | 81 / 5,599 | 2,998 |

The state-only proposal increased the observed fraction of failed training episodes from 1.19% to 1.45% relative to uniform. Mean completed episode length grew from 47.3 to 56.3 steps, leaving only one additional failure at equal interaction cost. Beta collected the most failures and covered the fewest distinct resets. These observations cannot establish why the methods differed. The evaluation bank was reused for diagnostics, baseline failures were rare, and numerical simulation warnings occurred. The test does not establish equivalence or rule out smaller effects.

Run python training_coverage.py and python compare_step.py to reproduce the [training coverage](training_coverage.json) and [all paired outcomes](continuation_comparison.json) from the archived run files.

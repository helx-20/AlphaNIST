# Matched training on a second node

The second node runs four independent two-GPU experiments. Every run keeps 4,096 environments per worker and 32 actions per update. The global PPO batch remains 262,144 actions. The four runs have independent distributed process groups, GPU locks, working directories and logs. All use the same 53,000 checkpoint and original reward with zero entropy bonus. Actions remain stochastic.

## Engineering checks

The [startup records](parallelChecks.json) verify the initial model, both workers’ catalogs, material assignments and first observations. The 966/967 controls agree on those inputs, optimizer step count and observation count, but their trajectories and final models differ across nodes. Use a control trained and evaluated on the same node as its comparison.

| Node | Workers | Run | Updates | Simulated actions | Completed | Safety failures | Pure timeouts | Endpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First | 966/967 | Ordinary | 36 | 9,437,184 | 149,516 | 2,014 | 314 | 4df81d4a |
| Second | 966/967 | Ordinary | 36 | 9,437,184 | 149,316 | 1,951 | 318 | 6e965c02 |
| Second | 966/967 | Score | 36 | 9,437,184 | 131,216 | 4,746 | 899 | 9220dd2c |
| Second | 966/967 | History | 128 | 33,554,432 | 547,918 | 7,707 | 1,591 | 751b2fed |
| Second | 970/971 | Ordinary | 36 | 9,437,184 | 149,691 | 2,037 | 259 | b8c03cc6 |
| Second | 970/971 | Mean | 36 | 9,437,184 | 134,780 | 2,457 | 462 | 68d9a430 |

These are short engineering runs. The 128-update run exercises the online proposal refresh and has more actions than the other checks. The event counts in this table describe training and do not measure policy quality.

For workers 970/971 the [staging code](parallel_start.py) reads the catalog and observation digests from the running control before its final ledger exists. It copies complete catalogs to the second job. The [final audit](parallel_report.py) matches the staging record against both finished training records. It also checks the worker seeds and materials. Each training log and report stays with its original node label.

The first offline replay of the history proposal exposed a last-bit difference on an empty history. The [replay calculation](slot_advantage.py) now returns the exact uniform distribution when all squared advantage history is empty. The per-draw check then passed with its original exact comparisons. No training code or data changed to resolve that discrepancy.

## Same-node comparison

At 1,000 updates compare ordinary PPO, [per-action safety branching](SCORE.md), [resampling from past outcomes](HISTORY.md) and [limited splitting with averaged returns](SEARCH.md). Use workers 66/67, the same training catalogs, an independent run of the starting policy and the same 20,480 trials on validation8741. This is a development comparison. It does not replace the original screening baseline or the independent confirmation procedure.

To reproduce the engineering checks, give the report directory containing the second node’s five log and report pairs and stage record, then the directory containing the original 966/967 control. Run the second command on the second node from its training log directory after evaluation.

    ./pyfast "$a/parallel_report.py" engineering "$review" . >parallelChecks.json
    ./pyfast "$a/parallel_report.py" study "$root" >parallelStudy.json

## Prior data and node identity

Both nodes use the Isaac Lab base 2b21af5 and the training snapshot 7b3b199 for these runs. The [reader](parallel_report.py) checks the unique host header, the reserved GPU pair, the directory of every saved model and the log digest. Evaluation binds the model, state table, evaluator version, placement, raw outcomes and summary. The same worker numbers do not imply the same generated catalog. Workers 970 and 971 have only 30 and 2,296 exact task/state matches across nodes, respectively. The four 66/67 comparisons use the original catalogs copied intact.

The [prior list](prior_tables.py) pins 56 training, screening, diagnostic, pilot and previously opened confirmation tables in order, including both nodes' 970/971 catalogs. They contain 448,234 distinct task/state combinations in total. The online-history selection additionally records the four training and four evaluation tables of the per-action score trial if it went to confirmation. Each new confirmation requires fresh catalogs and banks, with no intersection after dropping the start tag and normalizing signed zero.

To reconstruct the reference audit, use the training directories on either node. The digest uses Python's default JSON separators and dictionary insertion order.

    from search_confirm import Trial, references, load, distinct
    from prior_tables import verify
    paths = references(root, {'m1': Trial('score', 78, 1000)})
    info = load(root / 'validation8741/bank.pt')['info']
    record = distinct(info, paths, [], [])
    verify(record)

## Same-node results at 54,000

The [five audited evaluations](parallelStudy.json) use bank 8741
(3dab54f3) with the same 20,480 stochastic trials, 0.9 execution
limit and 15 s horizon. Training was uncapped. Each of the four runs
continued from the same 53,000 checkpoint for 262,144,000 actions
with workers 66 and 67. All three sampling methods finished above
ordinary PPO on this run. All paired intervals against ordinary
include zero.

| Policy | Clean | Macro | Won | Lost | Difference vs ordinary, pp [95% interval] | Safety | Pure timeout |
|---|---:|---:|---:|---:|---:|---:|---:|
| 53,000 | 20,206 | 98.662% | — | — | — | 214 | 60 |
| Ordinary PPO | 20,254 | 98.896% | — | — | — | 162 | 64 |
| 8-step mean | 20,287 | 99.058% | 181 | 148 | +0.161 [−0.020, +0.339] | 147 | 46 |
| Failure history | 20,278 | 99.014% | 178 | 154 | +0.117 [−0.063, +0.301] | 145 | 57 |
| Per-action score | 20,259 | 98.921% | 174 | 169 | +0.024 [−0.157, +0.210] | 159 | 62 |

Won and lost count trials with opposite outcomes on the same slot and
evaluation draw. Intervals resample matched initial-state slots by task,
conditional on this one trajectory of training per arm. The development
bank and training catalogs were already used on the first node.
These measurements do not add a new independent confirmation pair.
The earlier [two-pair check](SEARCH.md) of the mean rule remains in
the record. The [per-action](SCORE.md) and [history](HISTORY.md)
decisions still use their preselected first-node controls.

Each task has 4,096 trials. The table gives clean successes.

| Policy | Large gear | 16 mm peg | 12 mm peg | 8 mm rod | RJ45 |
|---|---:|---:|---:|---:|---:|
| 53,000 | 4,037 | 4,064 | 4,064 | 4,073 | 3,968 |
| Ordinary PPO | 4,027 | 4,064 | 4,070 | 4,078 | 4,015 |
| 8-step mean | 4,039 | 4,068 | 4,075 | 4,080 | 4,025 |
| Failure history | 4,044 | 4,063 | 4,061 | 4,075 | 4,035 |
| Per-action score | 4,040 | 4,059 | 4,067 | 4,077 | 4,016 |

The 8-step rule gained 10 RJ45 trials and 12 large-gear trials over PPO.
The history rule gained 20 and 17 respectively but lost nine on the
12 mm peg. The largest increase in collected failures came from the
per-action rule, which had the smallest observed gain in success.
The number of failures was not used to rank the policies.

| Arm | Model | Completed | Failed | Safety | Pure timeout | Failure ESS by start |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary PPO | 2695df90 | 4,562,800 | 51,241 | 39,402 | 11,839 | 51,241 |
| 8-step mean | 32ca153f | 4,146,164 | 63,702 | 48,426 | 15,276 | 48,059 |
| Failure history | 37e8f1dd | 4,667,767 | 83,248 | 68,175 | 15,073 | 58,535 |
| Per-action score | 0d5e5430 | 3,899,548 | 132,576 | 100,867 | 31,709 | 30,336 |

Training failures include every branch. ESS is the Kish effective
sample size of the failure coefficients after combining leaves of a
single start. It measures concentration, not the number of independent
gradient estimates. Solver faults were zero on all four runs.

Recompute from the second node's working directory with access to the
training logs, verified weights, raw records and evaluations.

    ./pyfast "$a/parallel_report.py" study "$root" > parallelStudy.json

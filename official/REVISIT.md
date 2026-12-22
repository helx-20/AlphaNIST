# Revisiting the first four comparisons

Both training seeds and test draws affected the apparent lead. On the original host the two new controls averaged 24 more successes than the screening control. On the parallel host the six new controls averaged 9.33 more. Both paired intervals include zero. These data give little reason to attribute the earlier results to a consistently weak control.

All eight pairs had completed their independent tests before this analysis. We placed their saved 54,000 checkpoints back on development table 8741. Each policy used the same 20,480 initial trials, action scaling of 0.9, stochastic policy and 15-second limit. No policy was retrained. The original [independent results](RESULTS_CN.md) remain the basis for decisions.

![Development and independent comparisons](revisit53.png)

[中文图](revisit53CN.png)

## Ordinary PPO on the original development table

Each row compares the 66/67 baseline with other trained controls on the same host. An independent training pair uses two adjacent worker seeds. The other controls receive equal weight. All intervals use paired resampling of initial slots within task, keeping the set of trained policies fixed.

| Host | Original successes | Other pairs | Mean successes | Pairs above original | Change, pp [95% interval] |
|---|---:|---:|---:|---:|---:|
| [Original](revisitOriginal.json) | 20,240 | 2 | 20,264 | 2 | +0.117 [-0.060, +0.294] |
| [Parallel](revisitParallel.json) | 20,254 | 6 | 20,263.33 | 4 | +0.046 [-0.102, +0.196] |

## Holding the test table fixed

The drop in a lead has two terms. The first is the change in the ordinary control, new minus original. The second is the change in the candidate in the reverse direction, original minus new. A positive number in either column reduces the original lead. Each pair here has one control and one candidate with the same worker seeds. All entries below are percentage points.

| Candidate | Original lead | New lead | Control gain | Candidate drop | Sum |
|---|---:|---:|---:|---:|---:|
| Periodic split | +0.146 [-0.044, +0.340] | +0.107 [-0.024, +0.242] | +0.117 [-0.060, +0.294] | -0.078 [-0.241, +0.077] | +0.039 [-0.203, +0.280] |
| Reset history | +0.117 [-0.063, +0.301] | +0.022 [-0.107, +0.158] | +0.042 [-0.128, +0.216] | +0.054 [-0.112, +0.217] | +0.095 [-0.135, +0.328] |
| Per-action split | +0.024 [-0.157, +0.210] | -0.156 [-0.310, -0.014] | +0.078 [-0.086, +0.238] | +0.103 [-0.076, +0.286] | +0.181 [-0.047, +0.415] |
| Lower copy limit | +0.127 [-0.059, +0.309] | +0.125 [-0.006, +0.260] | +0.017 [-0.156, +0.190] | -0.015 [-0.182, +0.162] | +0.002 [-0.226, +0.227] |

The original leads on the parallel host use the [matched repeats](parallelStudy.json) for reset history and per-action splitting, and the [fourth screen](variantStudy.json) for the lower limit. The original host selected the first three candidates. The matched repeats differ from the original historical screens and have no role in changing their selections.

## Holding the policies fixed

The two middle counts and the first difference are from the development table, with 20,480 trials per policy. The next difference uses four fresh tables totaling 81,920 trials per policy. The last column subtracts the independent difference from the development difference. This comparison changes the test draws while keeping the policy checkpoints fixed.

| Seeds | Candidate | Ordinary | Candidate successes | Dev net | Dev pp | Independent net | Independent pp | Change, pp |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 70/71 | Periodic split | 20,254 | 20,280 | +26 | +0.127 | -36 | -0.044 | +0.171 |
| 72/73 | Periodic split | 20,274 | 20,292 | +18 | +0.088 | +64 | +0.078 | +0.010 |
| 74/75 | Reset history | 20,256 | 20,255 | -1 | -0.005 | -87 | -0.106 | +0.101 |
| 76/77 | Reset history | 20,269 | 20,279 | +10 | +0.049 | -54 | -0.066 | +0.115 |
| 78/79 | Per-action split | 20,240 | 20,230 | -10 | -0.049 | -55 | -0.067 | +0.018 |
| 80/81 | Per-action split | 20,300 | 20,246 | -54 | -0.264 | -113 | -0.138 | -0.126 |
| 82/83 | Lower copy limit | 20,269 | 20,279 | +10 | +0.049 | -1 | -0.001 | +0.050 |
| 84/85 | Lower copy limit | 20,246 | 20,287 | +41 | +0.200 | +28 | +0.034 | +0.166 |

The periodic split and the lower copy limit retained leads of 0.107 and 0.125 percentage points when we changed training seeds and kept table 8741. The very same policies led by just 0.017 and 0.016 points on the fresh tables. Per-action splitting had already fallen behind on table 8741 after retraining. Starting with [group 13](FOLLOWUP.md), the screen compares two paired training runs across four development tables. The final test still uses separate seeds and unseen data.

## Verification

[Audit code](same_bank.py) binds both the development and independent runs to the archived reports and checkpoint digests. It checks all evaluation summaries against the trial records. The development table is shared across all methods and cannot serve as a new independent test.

    ./pyfast "$a/same_bank.py" "$root" original report > revisitOriginal.json
    ./pyfast "$a/same_bank.py" "$root" parallel report > revisitParallel.json
    ./pyfast "$a/revisit_plot.py" . revisit53.png
    ./pyfast "$a/revisit_plot.py" . revisit53CN.png --zh

# Output clipping in the independent MuJoCo replica

Frozen checkpoint. 20 tasks × 1,000 diagnostic starts, matched Gaussian noise by lane and tick. Clip sampled arm commands at factor × velocity limit × damping / stiffness / action scale. The gripper and simulator thresholds stay unchanged. This bounds the position target increment, not joint velocity.

Exclude entire numerically unstable episodes (1, 5, 0 per arm). Paired comparison excludes the union of 6 rows, leaving 19,994 starts. The contemporary unclipped replay differs in success status from the archive on 6/20,000 rows before filtering. Use the contemporary paired replay throughout.

|Factor|Success|Overspeed|Timeout|Success rate|Failures rescued / successes lost vs unclipped|Clipped steps|
|---|---:|---:|---:|---:|---:|---:|
|Off|19707|232|55|98.565%|0 / 0|0|
|0.9|19937|20|37|99.715%|260 / 30|169450|
|0.6|19941|3|50|99.735%|278 / 44|891617|

The tighter clip buys only four more net successes and adds 13 timeouts relative to 0.9. Neither prevents all overspeed failures. No policy was retrained. These counts do not transfer to Isaac Lab. See cap_eval.py, cap_report.py and cap_results.json for task and transition tables.

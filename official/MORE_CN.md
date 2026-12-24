# 两条策略从 64,000 轮再训练至 69,000 轮

两条分别从自己在第 64,000 轮关熵前的检查点恢复。原来第 65,000 轮的结果完整保留。主问题是开熵阶段再增加 4,000 轮，再用相同长度关熵收尾，五项任务等权成功率能否超过原来的终点。

## 训练和比较

- 复用原训练的共享策略、价值网络、观测归一化、Adam 状态和当前学习率。每条取自己的第五次 criticality 更新，逐槽重建 262,144 个初态的概率及权重，和两卡存档逐一比对。开局有一半概率在全库均匀抽取，另一半按首帧总失败风险抽取。全程只改环境抽样，不筛动作，奖励沿用原二值结果。
- 从第 64,001 至 68,000 轮熵系数为 0.006，从第 68,001 至 69,000 轮为 0。第 66,000 和 68,000 轮各更新一次风险模型，按开局所用的表记录权重。有分裂的一条继续跨任务选择中途状态，核对重启和换表后实际使用的首次打分。另一条始终不分裂。
- 保留两卡原有材质，重建环境，初始局龄为零。两条使用相同的新种子 70 和 71，开局随机数用 760070 和 760071。每卡 4,096 道，每轮 32 步，正式各 1,310,720,000 个仿真步。36 轮短测独立运行，不进入正式训练。短测在第 16 和 32 轮换表，第 24 轮之后关熵。
- 每千轮在原五库评估，共 102,400 局，每任务 20,480 局。执行时随机采样，限幅系数 0.9，时限 15 秒，剔除整局求解故障。五库已反复使用。按初态槽配对的区间不覆盖训练波动。
- 两条分别比较新 69,000 轮与原已关熵 65,000 轮，另列 64,000 至 68,000 轮开熵阶段变化和最后 1,000 轮变化。新 65,000 轮仍开熵，和原 65,000 轮除了熵系数还相差重启和种子，不能把差值都归给熵。两种方法训练起点已不同，横向差异包含之前的全部训练历史。
- 大库均匀 PPO 也保留相同 64,000 轮起点和相同新种子延长，作为同训练预算的比较。另列官方自适应 PPO，沿用该组自身开局方式，从已完成的第 59,000 轮恢复。两种对照分开解释。

[原两条训练方案](GROW_CN.md) · [原两条五库成绩](GROW_EVAL_CN.md) · [训练构建](more_build.py) · [来源检查](finish_lock.py)

## 复算训练记录

训练归档包括独立构建的程序、日志、模型、原始路径和初态库。公开仓库只保存程序和摘要。复算时在保存训练日志和短测报告的目录执行。下例中，`SRC` 指向仓库的 `official` 目录，`ROOT` 是私有训练数据目录，`PY` 是带有仿真依赖的 Python。清单来自训练提交 634aa3e，核验脚本用当前版本。

```bash
set -eu
work=$(mktemp -d)
"$PY" "$SRC/more_build.py" "$work/trainer" create > "$work/manifest.json"
"$PY" "$SRC/more_build.py" "$work/trainer" check | cmp - "$work/manifest.json"
mkdir "$work/check"
for file in more_state more_audit more_transfer test_more_state flow_proof global_audit global_replay pool_publish
do
    cp "$SRC/$file.py" "$work/check/"
done
export PYTHONPATH="$work/check:$work/trainer"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
"$PY" "$work/check/test_more_state.py"
"$PY" "$work/check/more_audit.py" "$ROOT" growplain 36 | cmp - SearchGrowplainS70U36.json
```

正式组用 5000 代替 36。分裂组用 growtree 和 SearchGrowtree。注意直接从源码目录启动会优先读到原 58,000 轮的模块。核验入口会检查策略来源、两次更新时间及拟合代码摘要。重建概率时保留原训练的 4 个 CPU 线程，以匹配双精度求和顺序。

# Feng 等（2026）怎样用成功场景训练

**普通通过的场景可以退出当轮抽样池，成功避险仍是训练样本。** 训练时场景是否入选、哪些动作交给策略、给动作多大优势，是三个不同的决定。论文的零均值条件值得直接检验。只看普通成功出现得多或每局梯度小，都无法判断删掉后是否改变更新方向。

[论文全文](https://www.nature.com/articles/s41467-026-69761-x) · [补充材料](https://pmc-oa-opendata.s3.amazonaws.com/PMC13046817.1/41467_2026_69761_MOESM1_ESM.pdf) · [作者软件存档](https://zenodo.org/records/12735669) · [本项目的成功局实测](NADE_GRADIENT_CN.md)

## 哪些场景参与训练

| 决定 | 论文与实现 | 对成功局的影响 |
|---|---|---|
| 重放什么场景 | [正文式 12–14](https://www.nature.com/articles/s41467-026-69761-x.pdf#page=9)将可避免的碰撞和险些碰撞的成功局列为有信息，集合内按原暴露概率重采。用规避轨迹判断碰撞能否避免，用最小相对距离小于 2.5 米近似判定险情。 | 普通成功与判为无法避免的碰撞均可不入选。2.5 米只适用于文中驾驶场景。 |
| 何时重新标记 | [补充 §2.1.9](https://pmc-oa-opendata.s3.amazonaws.com/PMC13046817.1/41467_2026_69761_MOESM1_ESM.pdf#page=22)用当前策略重评历史数据，标签双向变化。[训练入口](https://github.com/michigan-traffic-lab/Dense-Learning-for-AV-Training/blob/0384ce40ef02129eb41332def66f9511183a067e/main_training.py#L957-L1012)保留历史，再按最近状态重建名单。 | 过去碰撞、如今顺利通过的场景可退出。重放时跑成功也可能正是应学会的避险行为。 |
| 哪些步更新 | [补充式 29](https://pmc-oa-opendata.s3.amazonaws.com/PMC13046817.1/41467_2026_69761_MOESM1_ESM.pdf#page=15)以至少一个动作满足 $Q(s,a)\ne V(s)$ 定义有信息状态。[离线训练环境](https://github.com/michigan-traffic-lab/Dense-Learning-for-AV-Training/blob/0384ce40ef02129eb41332def66f9511183a067e/envs/gymenv_offline.py#L381-L422)允许模拟器自行走过非关键步，在关键步执行策略动作。 | 成功和失败都可剪辑。被跳过的非关键步通常仍需仿真，主要节约策略交互和学习样本。 |

实现中，训练抽样分支的 [ratio 为 1](https://github.com/michigan-traffic-lab/Dense-Learning-for-AV-Training/blob/0384ce40ef02129eb41332def66f9511183a067e/envs/gymenv_offline.py#L145-L205)。不能按变量名把它解释成只训碰撞。名单[合并了历史上属于不同来源的场景](https://github.com/michigan-traffic-lab/Dense-Learning-for-AV-Training/blob/0384ce40ef02129eb41332def66f9511183a067e/main_training.py#L119-L144)，[成功避险可被加入或保留](https://github.com/michigan-traffic-lab/Dense-Learning-for-AV-Training/blob/0384ce40ef02129eb41332def66f9511183a067e/main_training.py#L812-L888)。重评的“安全”标签与“险中成功”不同。名单来自过去的重放，不能假定它精确反映当前策略的真实风险。

## 无偏需要什么条件

把策略参数固定。设 $h(x)$ 是固定场景下碰撞概率对策略参数的导数，场景原概率为 $p(x)$，保留集合为 $\Phi$。令 $g=\Pr_p(x\in\Phi)>0$，$\mu=E_p[h]$，$b=E_p[h\,1_{x\notin\Phi}]$。只在保留集合按原比例重采时，

$$
E_{p(\cdot\mid\Phi)}[h]=(\mu-b)/g.
$$

[正文 Lemma 1](https://www.nature.com/articles/s41467-026-69761-x.pdf#page=8)和[补充式 22–24](https://pmc-oa-opendata.s3.amazonaws.com/PMC13046817.1/41467_2026_69761_MOESM1_ESM.pdf#page=14)依赖 $b=0$。这时平均方向保留，大小仍差 $1/g$ 倍，见正文 Remark 4。若仅要求方向相同，遗漏量恰好平行于原方向且不反转也可以。乘回 $g$ 后严格恢复原均值需要 $b=0$。

理想化地，某场景无论怎样微调策略都不会撞，或一定撞，则导数为零。概率为 0 或 1、参数为内点且概率可微时也可由极值得出这一点。单条带噪声的梯度估计仍可很大。一次通过、几次都成功、一次未触发距离阈值，都无法单独证明此条件。若保留 1% 的场景、平均梯度为 $(1,0)$，其余 99% 平均只有 $(0,1/99)$，总体梯度为 $(0.01,0.01)$。删后即使校正总量也只剩 $(0.01,0)$，方向已经偏转。

场景导数还要和**实际训练估计量**分开。若根据当下动作之后的结果再删样本，期望里多了一个依赖动作的指示量。上面的结论不会自动推广到这种删法、近似价值网络、优势标准化和多轮 PPO 更新。

## 成功局为什么仍有梯度

[论文的基础任务](https://www.nature.com/articles/s41467-026-69761-x)把撞车记为 −1、正常通过记为 0。[软件奖励分支](https://github.com/michigan-traffic-lab/Dense-Learning-for-AV-Training/blob/0384ce40ef02129eb41332def66f9511183a067e/envs/gymenv_offline.py#L497-L594)中，正常结束和正常重放结束的奖励为 0，离开道路、过慢等特殊结束路径还写有 −0.2 的分支。以下只讨论整局每步奖励都为零、正常终止的情形。

[公开主入口](https://github.com/michigan-traffic-lab/Dense-Learning-for-AV-Training/blob/0384ce40ef02129eb41332def66f9511183a067e/main_training.py#L1099-L1123)的 PPO 用完整回合，$\gamma=0.99$。[依赖](https://github.com/michigan-traffic-lab/Dense-Learning-for-AV-Training/blob/0384ce40ef02129eb41332def66f9511183a067e/requirements.txt#L13-L15)对应的 [RLlib 1.11 默认开 GAE、$\lambda=1$](https://github.com/ray-project/ray/blob/ray-1.11.0/rllib/agents/ppo/ppo.py#L39-L47)。[终止时末值为零](https://github.com/ray-project/ray/blob/ray-1.11.0/rllib/evaluation/postprocessing.py#L154-L182)，在通常的压缩序列上，[优势](https://github.com/ray-project/ray/blob/ray-1.11.0/rllib/evaluation/postprocessing.py#L96-L108)为

$$
\widehat A_0=\sum_{j=0}^{L-1}\gamma^j(r_{j+1}+\gamma V_{j+1}-V_j)
=G_0-V_0=-V_0.
$$

这是标准化前的值。模型若预期有风险，正常通过的样本可以给出正优势。即使固定状态上这类优势不变，乘上的动作得分 $\nabla\log\pi(a\mid s)$ 仍会变化，且 [RLlib 对合批后的优势做标准化](https://github.com/ray-project/ray/blob/ray-1.11.0/rllib/agents/ppo/ppo.py#L270-L284)。

**一个能手算的例子。** 等概率选两个动作，第一种不撞，第二种有 2% 概率撞，故准确期望价值为 −0.01。对第一个动作的 logit，两个动作的得分分别为 +0.5 与 −0.5。成功时优势 0.01，碰撞时 −0.99。成功局占 99%，贡献这一维梯度二阶矩的 1%，平均梯度贡献为 +0.00005，全部为 +0.005。直接拿回报乘得分时成功项恰为零，减价值基线后期望总和不变，成功项却不再为零。真实的多状态数据不能套用这个比例。

### 论文里的“趋近零”指什么

[补充式 44–46](https://pmc-oa-opendata.s3.amazonaws.com/PMC13046817.1/41467_2026_69761_MOESM1_ESM.pdf#page=20)给剪辑后的后续残差另乘跳步折扣。若只剩两个关键动作，跳过 $m$ 步，两个奖励均为零，末值为零，则

$$
\overline A_0=-V_0+\gamma(1-\lambda\kappa^m)V_1.
$$

有额外折扣时，即使 $\lambda=1$，也不能一般性地把它化成 $-V_0$。在所核主入口、环境返回值和 RLlib 默认优势计算中，未见将跳过步数传给 GAE 并额外乘 $\kappa^m$ 的路径。这里区分理论式和公开默认配置，未运行作者的训练，也不能断言所有发表实验都用同一配置。

[Remark 7](https://pmc-oa-opendata.s3.amazonaws.com/PMC13046817.1/41467_2026_69761_MOESM1_ESM.pdf#page=22)是在原优势方差非零、方差比例参数的最小值充分大等条件下比较**优势估计方差**，并讨论该参数继续增大时的极限。[图 18、式 69](https://pmc-oa-opendata.s3.amazonaws.com/PMC13046817.1/41467_2026_69761_MOESM1_ESM.pdf#page=28)报告的 88.4% 降幅来自表格网格环境，对区域 C 各起始状态的优势方差求和，与优先经验回放比较。不能据此推算驾驶成功局或本项目成功局的梯度方差降幅。

## 实验结果和装配任务

[正文表 1](https://www.nature.com/articles/s41467-026-69761-x#Tab1)在第 1,650 次训练后报告的自然驾驶碰撞率以 $10^{-5}$ 为单位。完整方法为 0.65，去掉险中成功为 1.22，取消场景筛选为 2.00，取消状态筛选为 3.31，单独取消状态重连为 0.94。它们是不同消融下的安全结果，不能代替对被删组平均梯度的测量。

我们的[冻结策略](cycle_rollout.py#L128)使用 $\gamma=0.995$、$\lambda=0.9$，按 [32 步片段估计优势](fork_returns.py#L70-L87)，保留中间价值及未终止时的段末估值。成功局占[两批原始带权二阶矩](FAILURE_JOINT_RESULT_CN.md)的 46.47% 和 48.59%。把成功局当成一类时，[独立样本投影](NADE_GRADIENT_CN.md)还能检出稳定的非零分量。值得查的是那些从未遇到险情的成功局是否也如此。

先用同一初态的不同结果、插入过程中风险上升、成功前长时间停滞等现象提出候选，把高风险后仍能纠偏的局保留。对拟排除部分同时报告原分布下的带权平均向量投影与波动。若仍有稳定信号，保留正的抽样概率并反向计权。若平均分量小但区间宽，只能说还分辨不出。

[独立枚举脚本](test_feng_advantage.py)覆盖两步跳跃、普通完整回合、片段末端估值、单步碰撞和删样偏差。在本目录执行 `python test_feng_advantage.py` 即可，无需数据或模拟器。

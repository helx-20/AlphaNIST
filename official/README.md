# Five-task NIST experiments

## 从 99.002% 继续提高成功率

从第 84,000 轮的同一模型出发，保留 PPO、奖励、开熵和原有训练设置，只改训练数据。测试始终从五个测试库的原始初态开始，每个模型共 102,400 局。主表沿用各自的原始动作噪声。要达到 99.9%，失败数需要从 1,022 局降到 102 局以内。

- **从哪些状态练起？** [给有时成功、有时失败的训练初态增加一倍份额](DENSE_BANK_CN.md)，再[允许从历史安全失败前八步重开](RETURN_STATE_CN.md)。[第 85,000–88,000 轮四点平均](RETURN_RESULT_CN.md)为 **99.085%**，比原库续训高 **0.131** 个百分点，同时 95% 区间为 [+0.063, +0.200]。与同表从头走相比，高 **0.100** 个百分点，区间为 [+0.035, +0.166]。区间反映固定模型的评测波动，每条线只训练了一次。
- **重开的优势来自哪里？** 第 88,000 轮，两条加份线各用自己的动作噪声时，重开多成功 56 局。[统一到起点噪声](COMMON_NOISE_RESULT_CN.md)后，只多成功 1 局。另看[互换噪声](RETURN_NOISE_RESULT_CN.md)、[六成噪声](RETURN_SCALE_CN.md)和[同一初态反复失败的次数](HUNDRED_REPEAT_88_CN.md)。
- **短训差距能否保持？** [长训方案](LONG_RUN_CN.md)以第 97,000–100,000 轮四点平均为主。另用[第 88,000 轮互换重开开关](RETURN_CROSS_CN.md)和[调整存档时点](RETRY_CLOCK_CN.md)分别检查前段训练的影响和重开时机。
- **梯度方差能否降一半？** 从四倍候选数据中平衡分组，冻结起点时，[整段梯度方差下降 64.05%，首小批下降 14.85%](BALANCE_RESULT_CN.md)。在另一批数据上完整执行 [20 步更新](BALANCE_UPDATE_RESULT_CN.md)后，策略参数增量的方差反而上升 14.38%。三项均与原时间顺序比较。参见[等概率抽样的限制](CLIP_LIMIT_CN.md)和[续训对照设计](BALANCE_TRAIN_CN.md)。
- **分裂的收益有多大？** [固定选中状态的上下界与算例](SPLIT_DESCENT_BOUND_CN.md)解释前缀、后缀和额外仿真成本怎样影响净收益。[动态选源与递归分裂](SPLIT_TREE_BOUND_CN.md)给出条件独立、等权分支下的必要条件。

## 开熵续训与分裂

- **同轮测试**　[固定五库的成绩和滑动平均](TRAINING_HISTORY_CN.md)从官方 54,000 轮起算。第 84,000 轮保留各自动作噪声，官方 PPO 为 **98.861%**，全库重采初态、不分裂为 **99.002%**。官方此后各点单独列出。
- **只调推理噪声**　同一对 84,000 轮模型把动作标准差减半，官方 **99.232%**，重采样 **99.431%**。重采样多成功 203 局。这是[补测的倍率](HALF_RESULT_CN.md)，未能分出 0.4、0.5 和 0.6 倍的高低。后续按开熵训练，推理调噪单列。
- **分裂是否加快训练**　[相同仿真预算的续训](FORK_RESULTS_CN.md)中，动态表与固定表上的独立分裂都未检出加速。[让分支的动作噪声一正一反](MIRROR_TRAIN_RESULT_CN.md)也没有提高增长斜率的明确证据。建议保留不分裂的重采样主线。
- **大量成功局能否直接删去**　两批普通开局中，成功局分别占原始梯度波动的 [46.5% 和 48.6%](FAILURE_JOINT_RESULT_CN.md)。[对照 NADE、D2RL 和实测平均梯度](NADE_GRADIENT_CN.md)，按整局成败筛选会改变当前估计量。

## 从官方 54,000 轮起步的早期筛选

五项任务共用一条策略。七种环境重采样方法和均匀 PPO 从同一份官方检查点出发，前 4,000 轮开熵，最后 1,000 轮关熵。按第 59,000 轮固定五库 102,400 局的五任务等权成功率筛选。另按相同收尾方式比较不同训练时长。原始轨迹、权重和本地启动脚本留在实验机器上。

第 59,000 轮，全库抽取初态、更新两次 criticality 且不分裂的策略成功率最高，为 **99.198%**。同预算均匀 PPO 为 **99.115%**。两组相差 85 局，七项比较的同时 95% 区间为 −0.025 至 +0.191 个百分点。筛选只用了一组训练随机数。

[换种子复核](FRESH_CN.md)中，两对在第 59,000 轮分别多成功 30 和 84 局，平均成功率为 99.131% 对 99.076%。差值 +0.05566 个百分点，配对 95% 区间为 −0.00058 至 +0.11417，**未达到预设复现标准**。第 57,000、58,000、59,000 轮三点平均差为 −0.03467 个百分点。按约定不启动第二轮。逐槽历史及两种风险抽样日程的多种子探索已暂停，目前优先跟踪单条训练路径随训练时长的变化。

[同预算延长到 65,000 轮](FLAT_EVAL_CN.md)，均匀 PPO **99.257%**，不分裂重采样 **99.223%**，加分裂重采样 **99.216%**。三条都在最后 1,000 轮关熵。两种重采样相比均匀组少成功 35、42 局，配对区间都跨零。相较各自的原 59,000 轮关熵终点，三组分别多成功 145、25、145 局。[逐段比较](HORIZON_CN.md)区分开熵阶段和收尾时的变化。

随后比较[开熵续训](REACH_CN.md)。[从 64,000 到 68,000 轮](HORIZON_PAIR_CN.md)，不分裂组多成功 162 局，加分裂组少成功 141 局。两条都按每 2,000 轮更新一次风险模型的方案继续训练。[同一套五库最近四点平均](TRAINING_HISTORY_CN.md)从官方配置 54,000 轮起算，各次关熵成绩不进入平均。

已完成的[69,000 轮关熵收尾](MORE_PAIR_CN.md)分别是 **99.327%** 和 **99.257%**。加分裂组少成功 72 局，配对区间为 −0.144 至 +0.004 个百分点。两条各自比原 65,000 轮多成功 107、42 局，均为各自当时观测到的新高。[六个收尾终点的 15 项同时区间](REACH_HISTORY_CN.md)对这两个增量都仍含零，且未计入重新训练的波动。大库均匀 PPO 的延长实验已暂停。

[连续开熵曲线与关熵收尾成绩](TRAINING_HISTORY_CN.md)从 54,000 轮共同起算。早期在开熵模型上额外关熵训练 1,000 轮，后续训练仍从关熵前的模型继续。官方 PPO 延长时始终保留熵系数 0.006。

| 问题 | 结果和方法 |
|---|---|
| 哪种方法入选？ | [七种方法的成功率、分任务和同时区间](CATALOG_RANK_CN.md) · [锁定记录](replicaChoice63.json) |
| 从哪里开始，和谁比？ | [起点与历史经验](BASELINE_CN.md) · [官方配置续训](OFFICIAL_CN.md) · [官方续训到 69,000 轮](SPAN_CN.md) · [官方持续开熵](STRIDE_CN.md) · [官方至 97 千轮](STRIDE97_CN.md) · [官方至 93 千轮](STRIDE93_CN.md) · [官方至 89 千轮](STRIDE89_CN.md) · [官方至 85 千轮](STRIDE85_CN.md) · [官方至 81 千轮](STRIDE81_CN.md) · [官方至 77 千轮](STRIDE77_CN.md) · [官方至 73 千轮](STRIDE73_CN.md) · [官方开局份额和仿真步数](OFFICIAL_STARTS_CN.md) · [官方长训曲线](SPAN_EVAL_CN.md) · [同预算均匀 PPO 和换种子规则](REPLICATION_CN.md) · [换训练种子结果](FRESH_CN.md) · [有条件的逐槽历史补测](EXPLORATION_CN.md) · [风险占比与三选一规则](SHARE_CN.md) |
| 五个任务怎样一起抽样？ | [全库初态与跨任务分裂](GLOBAL_CN.md) · [逐槽历史和轻量分裂](CATALOG_CN.md) · [各任务实际份额](CATALOG_TRAFFIC_CN.md) |
| 怎样区分训练记录和评测成绩？ | [统计口径](TRAIN_GAP_CN.md) · [按开局概率还原后的差距](GLOBAL_GAP_CN.md) |
| 对同一条均匀策略，哪些表更能找出失败？ | [全库风险排序](UNIFORM_TRANSFER_CN.md) · [任务比例和任务内选槽](UNIFORM_FACTOR_CN.md) · [按局长折算至相同步数](UNIFORM_BUDGET_CN.md) · [七档风险占比](UNIFORM_STRENGTH_CN.md) · [分段改变占比](MIXTURE_CN.md) |
| 每万步的失败量受什么影响？ | [局长和权重的前向估计](DURATION_CN.md) · [同槽成败配对](UNIFORM_PARTNER_CN.md) · [按来源统计的真实失败](GLOBAL_DIVERSITY_CN.md) · [与终点成绩的关系](CATALOG_YIELD_CN.md) · [高风险初态的净增局数](SCORE_BANDS_CN.md) · [高风险初态在收尾时的变化](COOLDOWN_BANDS_CN.md) · [各终点的风险分段](END_BANDS_CN.md) |
| 每次更新 criticality 后，哪些失败更容易识别？ | [近期留出](GLOBAL_REFRESH_CN.md) · [更新后才发生的开局](GLOBAL_FORWARD_CN.md) · [更新分档与本槽历史的作用](BAND_FACTOR_CN.md) |
| 分裂带来的失败有多少来自不同开局？ | [路径、开局与初态数](GLOBAL_DIVERSITY_CN.md) · [分支成败](GLOBAL_SPLIT_CN.md) · [延训分支权重](GROW_FAMILY_CN.md) · [四路与随机两路](GROW_FOUR_CN.md) |
| 只重采初态与叠加分裂，成绩有何不同？ | [固定和更新分类器的五库对照](GLOBAL_EVAL_CN.md) · [八条训练的完整曲线](CATALOG_EVAL_CN.md) · [五个检查点的联合比较](CATALOG_BAND_CN.md) |
| 最后关熵的 1,000 轮有哪些变化？ | [相对均匀组的变化](RELATIVE_CN.md) · [末三次均值和终点差](MEAN_CATALOG_CN.md) · [完成时间与动作噪声](TIME_CATALOG_CN.md) · [冻结策略的噪声互换方案](NOISE_PLAN_CN.md) · [只减小 58 千轮执行噪声](OPEN_NOISE_CN.md) · [同轮开熵策略的八维噪声](MATCHED_SCALES_CN.md) · [69 千轮互换噪声](MATCHED_OUTCOMES_CN.md) · [固定八维噪声的增量对照](COMMON_OUTCOMES_CN.md) |
| 在新旧策略间切换能多成功几局？ | [验证集选阈值](ROUTING_CN.md) · [路由试接](ROUTE_PILOT_CN.md) · [更新风险、不分裂的五库实测](ROUTE_FLOWPLAIN59_CN.md) |
| 延后关熵时间有帮助吗？ | [延训曲线](GROW_EVAL_CN.md) · [分裂差值的联合比较](GROW_BAND_CN.md) · [两次关熵终点对照](GROW_ENDPOINTS_CN.md) · [开熵阶段与收尾增量](HORIZON_CN.md) · [两条风险路径到 69,000 轮的增量](HORIZON_PAIR_CN.md) · [延训方案](GROW_CN.md) · [追加到 69,000 轮](MORE_CN.md) · [两条延训终点](MORE_PAIR_CN.md) · [续训到 73,000 轮](REACH_CN.md) · [84 千轮连续开熵的不分裂曲线](STEADY84_PLAIN_CN.md) · [80 千轮连续开熵的不分裂曲线](STEADY80_PLAIN_CN.md) · [76 千轮连续开熵的不分裂曲线](STEADY76_PLAIN_CN.md) · [73 千轮计划的加分裂曲线](REACH73_TREE_CN.md) · [开熵三组同轮比较](OPEN_TREND_CN.md) · [八点分段与跨段增速](OPEN_SEGMENTS_CN.md) · [同一噪声下的 16 千轮变化](PLATEAU_NOISE_RESULT_CN.md) · [84 千轮推理噪声六档实测](NOISE_GRID_RESULT_CN.md) · [官方开熵续训至 96 千轮的减噪对照](STRIDE_SCALE_RESULT_CN.md) · [在两档之间补测半噪声](HALF_RESULT_CN.md) · [84 千轮起关熵收尾](PLATEAU_CN.md) · [84 千轮开熵及关熵收尾](PLATEAU_OUTCOME_CN.md) · [分裂何时能降低梯度方差](FORK_VARIANCE_CN.md) · [冻结策略的梯度对照](FREEZE_CN.md) · [六种分裂梯度的实测](FREEZE_RESULT_CN.md) · [分裂时点和让位成本](SINGLE_RESULT_CN.md) · [与整批原始方差相比](SINGLE_SCALE_CN.md) · [利用自然结束后的空道](RESET_ROOM_RESULT_CN.md) · [校正梯度尺度后复算](FREEZE_AMPLITUDE_CN.md) · [多走后缀要省多少方差](FORK_OPPORTUNITY_CN.md) · [分裂后一直走到首局结束](CYCLE_CN.md) · [后缀收益和实际成本](CYCLE_RESULT_CN.md) · [独立比较分裂选源](FORK_HEAD_RESULT_CN.md) · [分任务核对两份名单收支](FORK_PARTS_CN.md) · [同一名额改分多路的推算](FORK_MULTI_HEAD_CN.md) · [按步扣除成本的误差界和名单](FORK_PRICE_CN.md) · [独立检验按步扣费](FORK_NET_CN.md) · [按步扣费实测](FORK_NET_RESULT_CN.md) · [按步扣费后多路推算](FORK_MULTI_NET_CN.md) · [分开检验权重、收益和时长](FORK_FACTOR_CN.md) · [五种选源的分项结果](FORK_FACTOR_RESULT_CN.md) · [三次独立采集的影响分析](FORK_INFLUENCE_CN.md) · [分裂首步互减优势](SIBLING_CN.md) · [首步改动在整批中的作用](WHOLE_DESIGN_CN.md) · [首步互减的整批复核](WHOLE_RESULT_CN.md) · [整批数值复核](WHOLE_PRECISION_CN.md) · [打乱分组与二十步优化重放](SHUFFLE_RESULT_CN.md) · [首步和其余梯度的交叉项](WHOLE_TERMS_CN.md) · [单步 Adam 对照](ADAM_DESIGN_CN.md) · [首步互减的单步结果](ADAM_RESULT_CN.md) · [分裂名额与边际成本](FORK_QUOTA_CN.md) · [第 24 名以后的成本](FORK_EXTENT_CN.md) · [扩大名额的实测设计](EXTEND_DESIGN_CN.md) · [扩大名额的实测结果](EXTEND_RESULT_CN.md) · [按分裂时点重排名额](QUOTA_CN.md) · [同一批开局连续检查的验证方案](SEQUENCE_CN.md) · [混合年龄分裂的实测](STREAM_RESULT_CN.md) · [开局概率与梯度方差](PROPOSAL_MOMENT_RESULT_CN.md) · [换表及分裂的实际抽样比较](PROPOSAL_SPLIT_RESULT_CN.md) · [十档表相对全库均匀的配对比较](PROPOSAL_UNIFORM_CN.md) · [同一分裂名额下的换表差和均匀参照](PROPOSAL_JOINT_CN.md) · [分任务方差变化与副本成本分摊](TASK_CREDIT_CN.md) · [按任务改开局占比的条件估算](FORK_MIXTURE_CN.md) · [改五任务概率后的分段复算](FORK_MIXTURE_RESULT_CN.md) · [逐槽估计梯度与局长](SLOT_RESULT_CN.md) · [逐槽换表、分裂与提前释放的联合实测](SLOT_SPLIT_RESULT_CN.md) · [用当前存活数决定释放时机](FORK_STOP_RESULT_CN.md) · [仅剩一路时调节保留概率的上界](SURVIVOR_RESULT_CN.md) · [逐槽换表与副本释放方案](SLOT_SPLIT_CN.md) · [固定表实训的筛选顺序与判据](FIXED_SPLIT_CN.md) · [固定开局表选择和迁移结果](FIXED_DECISION_CN.md) · [固定表对照续训的八点成功率](FIXED_RESULT_CN.md) · [开局表固定时的训练样本与耗时](FIXED_LEDGER_CN.md) · [开局损失与多看一路发现的失败](FIXED_FAILURES_CN.md) · [RJ45 的事前分任务复查约定](FIXED_RJ45_CN.md) · [固定表的 RJ45 对照](FIXED_RJ45_RESULT_CN.md) · [固定与动态开局表的实训差异](FIXED_CROSS_RESULT_CN.md) · [固定表的执行噪声与分裂对照](FIXED_PROBE_RESULT_CN.md) · [八点斜率能分辨多大差异](SLOPE_ROOM_CN.md) · [按原开局合并失败权重](ROOT_FAILURE_CN.md) · [成功局的梯度与等步数下的有效失败数](FAILURE_JOINT_RESULT_CN.md) · [独立检验失败权重与策略梯度的共同优化](FAILURE_DESIGN_RESULT_CN.md) · [成功、安全失败与纯超时的贡献](FAILURE_PARTS_CN.md) · [NADE 与 D2RL 的方差条件和成功局梯度检验](NADE_GRADIENT_CN.md) · [Feng 2026 训练时如何处理成功局](FENG_TRAIN_CN.md) · [装配中普通成功的梯度与同状态重试](INFORMATIVE_RESULT_CN.md) · [用历史筛选下一局与检验梯度方向](HISTORY_RESULT_CN.md) · [联合优化失败权重与减少补测的方案](FAILURE_OPT_CN.md) · [短局来源与成本拆分](PROPOSAL_TAGS_CN.md) · [连续检查下的时点分配实测](SEQUENCE_RESULT_CN.md) · [混合年龄分裂的验证方案](STREAM_CN.md) · [预测方差与时长的重拟合方案](REFIT_CN.md) · [分裂打分器的留出校准](REFIT_RESULT_CN.md) · [分裂打分器加深和微调对照](FORK_DEPTH_RESULT_CN.md) · [新旧打分和提前检查的独立验证](TRIAL_RESULT_CN.md) · [相隔八千轮的分裂对照方案](FORK_TRANSFER_CN.md) · [分裂打分器在 80 千轮的实测](FORK_TRANSFER_RESULT_CN.md) · [局龄校正与可回放候选范围](FORK_AGE_CN.md) · [两端回放和入选线附近的偏差](FORK_AGE_RESULT_CN.md) · [单步基线校正与分裂的交互](FORK_BASELINE_CN.md) · [不同分裂名额的成本与方差](CAPACITY_RESULT_CN.md) · [新版打分器下的检查时机与借道量](PACE_RESULT_CN.md) · [反向高斯扰动的配对试验方案](FORK_MIRROR_CN.md) · [预测净分的择时上界和在线等待规则](FORK_TIMING_RESULT_CN.md) · [真实训练中不同年龄争用空道](MIXED_CLOCKS_CN.md) · [同名额比较的复查方案](FORK_RECHECK_CN.md) · [固定名额的复查结果](FORK_RECHECK_RESULT_CN.md) · [同起点检验分裂是否加速](RENEW_DESIGN_CN.md) · [分裂按净收益排序](PRICE_DESIGN_CN.md) · [分裂按净收益排序的五库结果](PRICE_OUTCOME_CN.md) · [净收益排序延长四千轮](PRICE_EXTEND_CN.md) · [五点同比缩小推理噪声的实测](DOSE_RESULT_CN.md) · [两种噪声下的分裂和大批量曲线](SCALE_PATH_RESULT_CN.md) · [两段训练的副本成本与失败数](PRICE_TRAFFIC_CN.md) · [冻结筛选和八点实训判据](SPRINT_CN.md) · [新版分裂的开局占用、失败与耗时](SPRINT_LEDGER_CN.md) · [分裂的耗时和方差收支](SPRINT_CLOCK_CN.md) · [开局数与额外失败的拆分](SPRINT_FAILURES_CN.md) · [新版分裂与不分裂的实训曲线](SPRINT_RESULT_CN.md) · [用后续动作噪声校正前缀的冻结梯度对照](FUTURE_CREDIT_RESULT_CN.md) · [状态校正、常数基线和分裂的额外收益](FORK_BASELINE_RESULT_CN.md) · [段末随机让位与同刻副本收益](BOUNDARY_RESULT_CN.md) · [空道借用上限与分裂次数](LOAN_RESULT_CN.md) · [分裂加原始重采样相对均匀开局的总变化](FORK_TOTAL_RESULT_CN.md) · [两路共同存活时互作基线](TWIN_RESULT_CN.md) · [反向噪声与独立二分的三路对照](FORK_MIRROR_RESULT_CN.md) · [反向分裂上加第三路的成本](FORK_TRIPLE_RESULT_CN.md) · [分裂覆盖的方差、两路相关性和步数代价](PAIR_SCOPE_CN.md) · [六成噪声下的前七点复查方案](SPRINT_PROBE_CN.md) · [八点实训中两种销与 RJ45 的相对变化](SPRINT_TASKS_CN.md) · [分任务的早晚完成与推理噪声](SPRINT_TIMING_CN.md) · [分任务的已选和未选来源收支](FORK_TASKS_CN.md) · [按固定 Adam 分母拟合分裂收益的方案](FORK_SCALE_CN.md) · [两种梯度目标的拟合外比较](FORK_SCALE_RESULT_CN.md) · [放开分支路数的空间](FORK_FRONTIER_RESULT_CN.md) · [分裂检查频率与时机](CADENCE_RESULT_CN.md) · [推理噪声六成的五点对照](DOSE_CN.md) · [4000 轮的实际开局和副本步数](RENEW_TRAFFIC4000_CN.md) · [4000 轮的失败开局分解](RENEW_FAILURES4000_CN.md) · [4000 轮的失败标签方差](RENEW_BINARY4000_CN.md) · [4000 轮的分裂覆盖与漏选](RENEW_ACCESS4000_CN.md) · [提前检查与 RJ45 风险分档](EARLY_ACCESS_CN.md) · [早期分裂的实测设计](EARLY_FORK_CN.md) · [已有分支减半的对照](FORK_FILTER_CN.md) · [早期分裂的前缀和后缀实测](EARLY_FORK_RESULT_CN.md) · [三组分裂续训的五库结果](RENEW_OUTCOME_CN.md) · [每轮双倍样本的机制对照](QUAD_DESIGN_CN.md) · [双倍样本的五库实测](QUAD_OUTCOME_CN.md) · [同样仿真步数的比较](QUAD_EQUAL_CN.md) · [36 轮的实际开局和副本步数](RENEW_TRAFFIC36_CN.md) · [36 轮的失败开局分解](RENEW_FAILURES36_CN.md) · [36 轮的失败标签方差](RENEW_BINARY36_CN.md) · [36 轮的分裂覆盖与漏选](RENEW_ACCESS36_CN.md) · [与本组此前最佳终点比较](REACH_HISTORY_CN.md) · [73 千轮计划的不分裂曲线](REACH73_PLAIN_CN.md) · [五库实测与四点滑动平均](TRAINING_HISTORY_CN.md) · [第六、七次风险更新](MORE_REFRESH_CN.md) · [加分裂曲线](MORE_TREE_CN.md) · [不分裂曲线](MORE_PLAIN_CN.md) · [风险模型更新](GROW_REFRESH_CN.md) · [后期失败覆盖](DRIFT_CN.md) · [更新频率对照](FREQUENCY_CN.md) · [多刷新一次能否多识别后续失败](FREQUENCY_RISK_CN.md) · [更新频率的耗时和抽样核对](FREQUENCY_CLOCK_CN.md) · [72,000 轮开熵频率对照](RAPID_CN.md) · [开熵更新频率实测](RAPID_EVAL_CN.md) · [更新频率五库结果](FREQUENCY_EVAL_CN.md) · [失败初态覆盖](GROW_SLOTS_CN.md) · [共同初态与相同开局数](COMMON_SLOTS_CN.md) · [风险表的后续表现](FUTURE_CN.md) · [放宽分支权重回放](GROW_LOSS_CN.md) · [直接关熵结果](COOLDOWN_EVAL_CN.md) · [直接关熵方案](COOLDOWN_CN.md) · [同预算均匀组](FLAT_CN.md) · [三条同预算曲线](FLAT_EVAL_CN.md) · [同一起点的抽样与熵对照](MATCH_CN.md) · [比较两次更新](LAG_CN.md) |
| 收尾时只改初态或再加分裂，各有何作用？ | [从两个 64,000 轮起点分别做三组对照](FINISH_CN.md) |

筛选使用原二值奖励，只改变环境抽样与相应的概率校正。推理全程使用新策略。五张测试表已多次用于开发，按初态槽配对的区间只反映给定模型的评测波动。每种方法先训练一次，选中后再换训练种子与均匀 PPO 配对复核。

## 此前的实验 · 从 53,000 轮续训

[五任务成功率对照 · 筛选与独立复核](RESULTS_CN.md) · [Decision rules](SEARCH.md#confirmation) · [Allocation by start type](COPY_ALLOCATION.md) · [Reset sampling studies](RESET_STUDIES.md)

The [ordinary and recursive continuations](TARGET.md#matched-1000-update-results) and the [combined experiment](JOINT.md) start from model 53,000. They draw tasks equally and target uniform initial states within each task. Each continuation uses a shared five-task policy and two training GPUs. The checkpoint and rollout data stay outside this repository.

| Question | Evidence and reproduction steps |
|---|---|
| Does fitting the value function before changing the policy help? | [Frozen replay, independent check and release decision](WARM.md) |
| How does the zero-bonus run change with more training? | [Continuation from 54,000 to 59,000](EXTENSION.md) |
| Does the same classifier still find unsafe continuations? | [Matched frozen-policy replay](DRIFT.md) |
| Do safety splits help after longer training? | [Paired curves and changes since the first reading](LONG.md) |
| Does risk resampling beat ordinary PPO at the same budget? | [Screens and independent replication](SEARCH_RESULTS.md) |
| How do the sampling parameters affect success? | [Parameter screens and replications](SAMPLING.md) and [study design](VARIANTS.md) |
| Can timing scores locate safety failures sooner? | [Frozen policies at matched copy counts](TIMING.md) |
| Did the first improvement repeat on fresh data? | [Longer history and the unchanged repeat](LONG_MEMORY.md) and [breakdown by start family and task](MEMORY_CELLS.md) |
| How are the memory comparison and catalog checks matched? | [Same-seed comparison](DECAY.md) and [cross-catalog evaluation plan](FAMILIAR.md) |
| Is the development control unusually weak? | [Same-table replays](REVISIT.md) |
| What happens when only failures cost one? | [Matched continuations, timeouts and action noise](FAILURE.md) |
| What does a lower success rate say about reward? | [Completion times, discounting and terminal gradients](REWARD.md) |
| How many simulator steps trained the starting policy? | [Task counts and their bounds](#training-cost-through-model-53000) |
| Does training on every collected transition help? | [Matched validation](JOINT.md#held-out-results) and [learner coverage](JOINT_RESULTS.md) |
| Can the classifier pick safety failures at reset and during a rollout? | [Qualification, fresh copies and combined weights](JOINT.md) |
| Does the reset weight recover the evaluation start distribution? | [Frozen original starts and online runs](TARGET.md) |
| Does equal time sampling per episode improve the score? | [Safety and timeout ranking](CAUSES.md) |
| Where do additional failures come from? | [Recursive branching and shared starts](TREE.md) |
| How many different failures actually reach the optimizer? | [Resampling and full weighted PPO](COVERAGE.md) |
| What happened with the upstream adaptive sampler? | [One split and retrospective replay](BALANCED.md) |
| How did the policy and classifier scale? | [Matched continuations and classifier datasets](STABLE.md) |

## Training cost through model 53,000

The shared policy received **8,388,739,072** simulator actions. Each of 42,001 single-worker and 11,000 dual-worker updates used 4,096 environments per worker and 32 actions per environment. At 65,536 environments and 32 actions per update this is 4,000.0625 updates of experience. The [paper](https://arxiv.org/html/2610.13354v1#S5) uses 25,000 updates at 64K environments for the 20-task training comparison. The interaction ratio is 16.0%. Batch size, task mix, reward history and number of optimization steps differ.

| Checkpoint indices, inclusive | Reward | Environments | Actions |
|---|---|---:|---:|
| 0–36,400 | Per-task shaping | 4,096 | 4,771,151,872 |
| 36,401–42,000 | Upstream | 4,096 | 734,003,200 |
| 42,001–53,000 | Upstream, 40% RJ45 starts | 8,192 | 2,883,584,000 |

The [15-segment audit](budget53000.json) follows the actual continuation path and checks the observation counts of both networks at every boundary. Only actions used to train this model count toward its budget. Independent experiments, post-checkpoint tail steps, validation and repeated optimization passes are excluded. The two networks see the same transitions.

| Task | Assigned actions | Upper bound | Clean validation successes out of 4,096 |
|---|---:|---:|---:|
| Large gear | 684,841,540 | 698,079,812 | 4,046 |
| 16 mm peg | 1,730,913,207 | 1,744,151,479 | 4,057 |
| 12 mm peg | 1,928,753,411 | 1,941,991,683 | 4,071 |
| 8 mm rod | 1,472,868,468 | 1,486,106,740 | 4,071 |
| RJ45 | 2,558,124,174 | 2,571,362,446 | 3,964 |

Task counts cover 99.842% of actions. Three segments end inside a 100-update reporting window. The 13,238,272 actions in those partial windows have a known total and an unknown task split. Each upper bound assigns that entire residual to one task, so the upper bounds cannot be added. Task counts measure exposure inside one shared policy. They cannot predict the cost of training separate policies.

Run `training_budget.py` in the original training directory. The [validation report](jointComparison.json) uses 512 trials per task and seed across eight seeds. It follows the task-conditional sampling rule of Figure 7, with a local frozen mixed catalog, a five-task subset and an extra action cap of 0.9. The paper uses 32 trials per task and seed across five seeds. Its 98.2% figure describes training success.

## Pinned environment and early pilots

IsaacLab release/3.1.0 at 2b21af59b17d7dd645db68b61eb457d396cfbf9f, locked kitless Newton and RSL RL extras 6.0.0.2. Install the source checkout and its locked dependencies in Python 3.12. From a writable run directory use the environment's Python:

    python /path/to/official/test_guard.py
    NIST_CAP=0.9 python /path/to/official/train.py --seed 42 --num_envs 128 --max_iterations 4

Set NIST_CAP=0 for the unbounded counterpart. The guard caps a copy of the sampled normalized arm action using the official actuator velocity times damping divided by stiffness and relative action scale, times the factor. Finger unchanged. PPO stores latent actions. This is a steady-state proxy, not a guarantee on measured velocity.

Both arms exclude solver_fault from reset monitoring. The default uses official 32-step PPO with provisional local updates. Each checkpoint is staged as .unverified and becomes a .pt only once every lane has terminated at or after the checkpoint tick, without solver faults. A fault aborts the run before its next update. Discard all unverified states, results and logs for learning or evaluation. Only resume from a verified checkpoint, with fresh resets and a new seed. A final frozen stochastic tail closes outstanding episodes without further updates. The tail is charged separately. Use only local tensorboard logging. The original pilot ran on one GPU. Later dual-GPU continuations use the distributed guard. All ranks sum fault counters and reduce the oldest lane completion tick by MIN. Only rank zero stages and publishes files. All ranks participate through the frozen tail. AUDIT counters are cumulative solver faults, done, abnormal, success, clipped actions by lane-step. Flags need not be disjoint. These are training diagnostics only.

The earlier episode queue at c69edca delayed rows until episode closure. Its 24-window 512-lane pilots (seed 42) showed substantial pre-update KL on older rows and both learning rates reached the floor. Do not use those checkpoints. check_run.py audits those historical FILTER logs only. test_commit.py checks the new staging and late failure path.

## Evaluation protocols

Use evaluate.py with MODEL pointing to a validated local .pt, RESULT a new json path, EVAL_SEED (default 7341) and NIST_CAP (0 or 0.9). It samples stochastic actions and records each lane's first episode, excluding solver faults entirely.

* Without MIXED_BANK: official play_mode random starts, 500-state table, 14 seconds. LANES defaults to 512. grid_report.py requires identical initial observation hashes and lane tasks in the four ordered arms (train/test off/off, off/on, on/off, on/on).
* With MIXED_BANK set to a local bank path and LANES=640: 15 seconds, 20 tasks, five seeds, 32 uniform draws with replacement per task per seed. The first invocation creates the table using official mixed reset generation. Keep that file fixed for every checkpoint and verify its SHA-256. Do not run concurrent creators. mixed_report.py computes per-task success excluding simultaneous safety flags, then averages over tasks and seeds. This approximates the [paper's scaling protocol](https://arxiv.org/html/2610.13354v1#S5) with a newly generated bank. The original evaluation states and exact seeds are not assumed.

The local 7341 bank is described in mixed_bank.json (rows by reset family, columns by variant). Set BANK_SHA256 to its recorded hash when reusing it. Initial geometry uses the same frame transforms as variant_progress_context. Record horizontal offset in metres, signed vertical offset in metres, and absolute wrapped roll plus pitch in radians before the first action. Report alignment and early completions separately, without changing the primary denominator. A fixed catalog and identical sampled row indices do not guarantee bitwise reproducibility of simulation.

### Rollout storage preparation

Run `CUDA_VISIBLE_DEVICES='' python official/test_cloud.py <trusted IsaacLab checkout>/source/isaaclab_tasks/isaaclab_tasks/contrib/nist/mdp/observations.py` in the official environment. The test executes the local upstream Warp kernel on CPU with synthetic transforms. Tables are per-shard, mesh IDs and world poses per step. Take snapshots alongside the raw observation before acting, while keeping the original actor inputs. CPU replay is approximate. Verify against actual GPU observations including reset boundaries before using for offline fitting. This helper does not collect episodes or filter faults.
World poses must remain float32 throughout capture, storage and replay. Do not upcast previously quantized poses. Store the pre-action frame for each transition, including the last action. A done lane returns the next reset observation. restore returns the observation after the configured [-2, 2] clip. The CPU test checks both raw kernel coordinates and actor inputs including out-of-range coordinates.

### Single-task large gear baseline

Use NIST_REWARD=gear-v0r with train.py, seed 42, 4096 lanes, and NIST_CAP=0 or 0.9. Unset NIST_REWARD for the prior 20-task binary run. Before reward integration, CPU test_shaped.py checks the s1 contribution including the 40 ms timestep. The two distance terms have weights 0.15 and 0.20. Success replaces shaping and pays 1.005. All other penalties, solver handling and termination conditions stay in place. A temporary view of the reset accumulator plans seven start labels for one assembly, with official adaptive sampling. Both live mesh IDs must match gear_mesh_large. The actual scene retains all geometry tables. The source experiments used 65,536 lanes. Their iteration counts are not performance predictions here. Do not use the 20-task evaluation aggregate to report this single-task baseline.

For gear evaluation use evaluate.py with NIST_REWARD=gear-v0r, LANES=2048, MIXED_BANK set to a new gear-only file and EVAL_SEED=7341. Freeze and check its BANK_SHA256 for subsequent runs. Use gear_report.py instead of mixed_report.py. This setting uses 32,768 stochastic starts sampled uniformly with replacement from the seven-label bank at the training horizon (350 ticks). It does not imply the same number of unique starts. Exclude solver failures. Safety flags take precedence over success in reporting. Cross-check identical bank and slot draws across model/cap combinations. Training banks are generated separately and can differ despite matching seeds.

### Five-task shared baseline

Use NIST_REWARD=five, seed 42, 4096 lanes, NIST_CAP=0 or 0.9 in separate runs. The actor and critic are shared across the five tasks within each run. Reward terms are adapted from the supplied December 18 NIST recipes. The live reset cell selects the rate before reset, with both mesh IDs checked. No task indicator was added to the observations.

|Column|Task|Recipe|Success before other costs|Added safety cost|
|--|--|--|--|--|
|0|large gear|v0r s1|1.005|0|
|1|peg 16|v0 s4f|1.01|0.5|
|2|peg 12|v4 s4f|1.01|0.5|
|3|rod 8|v2 s4f|1.01|0.5|
|4|RJ45|b0 W|1.00|0|

The safety union covers speed, bounds, and assembly contact force. Timeout alone has no additional cost. Official penalties and solver exclusion still apply. FIVE_BANK gives counts by reset label and task. FIVE_WINDOW every 100 iterations reports per-task steps, completions, successes without safety, safety terminations and integrated custom reward excluding official costs. These are provisional training counters, not evaluation. Check test_five.py before use.

For five-task evaluation run evaluate.py with NIST_REWARD=five, LANES=2560, EVAL_SEED=7341 and a dedicated MIXED_BANK. Freeze its BANK_SHA256 for subsequent runs. Each of 64 batches draws 512 starts per task uniformly with replacement from the corresponding frozen slots. Use five_report.py to report each task (32,768 attempts before solver exclusions), plus the equal-weight mean of the five valid rates. Check the same slot draws and bank for all comparisons. This uses the attachment's 350-step training horizon. Safety takes precedence for evaluation and diagnostic counts. The training reward retains independent success and failure terms.

### Continuing a verified five-task run

Set `NIST_CONTINUE` to the absolute path of a published `model_N.pt` from the matching single-GPU run. Keep the same lane count and cap, use a fresh seed for each continuation (same new seed across arms), and pass **additional** iterations. For example, in the pinned runtime with the same Python launcher as training:

    NIST_REWARD=five NIST_CAP=0.9 NIST_CONTINUE=/path/to/previous_five_4096_0.9/model_24999.pt python /path/to/official/train.py --seed 43 --num_envs 4096 --max_iterations 5000 --run_name five_4096_0.9

For the uncapped run use `0` in the cap, source directory suffix and run name. Check the first AUDIT learning rate against that checkpoint's optimizer. Model 24999 contains 25,000 updates. This example runs indices 25000 through 29999 in a new directory. Environment state and adaptive reset statistics restart. AUDIT and FIVE_WINDOW ticks are local to the new run, so the first 3200-tick window covers updates 25001–25100.

Single-GPU five-task runs log FIVE_SLOTS every 16,000 local ticks (500 updates). Each task row contains assigned slots, measured slots, slots with a full history, and the unweighted mean of measured slot rates (null if empty). These use the official monitor's success flags. Full histories can contain old outcomes. This snapshot does not restore previous reset statistics or replace frozen-bank evaluation.

### RJ45 continuation and state risk pilot

From the published single-GPU 42000 model, launch train.py under torchrun with two ranks, --distributed --num_envs 4096 --max_iterations 3000 --seed 48 --run_name five_4096_0. Set NIST_CONTINUE to the checkpoint, NIST_CAP=0, NIST_REWARD=five-official, NIST_RJ40=1. Each rank has its own bank. Task probabilities are 15/15/15/15/40 percent at reset. Combined steps through model k are 5505155072 + (k-42000)*262144. Changing the batch size, seed and sampling together precludes attributing gains solely to the sampler.

For selection, FIVE_SECONDS=15 FIVE_QUICK=1 EVAL_SEED=8741 LANES=2560 NIST_REWARD=five NIST_CAP=0.9 uses 4096 episodes per task sampled with replacement. Freeze MIXED_BANK after the first run and check BANK_SHA256. This is a validation set. The earlier 7341 bank is separate.

For state_risk.py, use evaluate.py on frozen model 45000 with the same duration and execution cap, unset FIVE_QUICK and BANK_SHA256, and set CAPTURE_DIR to each new <prefix>-{train,valid,diag} directory under the bulk rollouts root, MIXED_BANK to its bank.pt and RESULT to its index.json. The pilot uses seeds 150000/151000/152000 with 8/4/4 batches of 2560. Run state_risk.py <prefix> <checkpoint>. It checks bank intersections against both evaluation banks and between splits. The 294 inputs are the 150 policy features and every 16th point of the three cloud groups. No current action, horizon label or outcome is an input. All retained pre-action steps receive the first terminal outcome, including full timeouts. Solver faults are dropped by the recorder. Train on all steps at their natural frequency with unweighted cross entropy, stop after six epochs without a relative 0.1% validation improvement and restore minimum validation loss. Longer episodes have more weight. Report diagnostic discrimination separately at reset and later times. These are per-step metrics, with correlated steps within an episode.

For subsequent fits, append `--refine` to the state_risk.py command to include validation checkpoints every 50 updates during the first epoch. Patience still uses epoch-end losses. The selected weights minimize loss over all measurements. The summary records first_epoch_ce and best_update. The original frozen 45000 trial uses the default epoch-end selection.

RISK_WINDOW logs per-task sums over 100 updates for future official-reward runs. Snapshot episode_ratio before the environment step, defaulting to one for ordinary sampling. A failure is a termination without a clean success, including timeouts. Solver faults abort the provisional run before window publication. Combine rank totals before division. raw10k and weighted10k divide failure count and sum of failure weights respectively by actual task steps in units of 10,000. normalized10k divides weighted failures by weighted steps in the same units. step_ess and done_ess use step and completed-episode weights separately. These measure collection and expected sampling mass before PPO minibatch draws. They do not measure realized gradient contribution.

When a reset accumulator exposes episode_ratio before runner installation, risk_draw.py replaces only the feedforward minibatch index schedule. GAE uses intact trajectories. Randomly permute transitions, then systematically resample in proportion to the reset ratio within each rank and rollout. A separate random stream supplies one offset. Equal weights reproduce the original permutation. Each epoch reuses the same selected indices, matching upstream epoch reuse. RISK_DRAWS reports per-task [total transition appearances, failed terminal appearances], including all epochs and duplicates. Earlier transitions from failed episodes are not labeled as terminal. The policy likelihood ratio remains unchanged. Observation and advantage normalization still see the collected distribution. This finite-window approximation does not establish unbiased PPO gradients.

For the earlier adaptive comparisons without NIST_TARGET_DIR, set NIST_RISK_PREFIX to the frozen classifier prefix and NIST_RISK_MODE to guided, split or control. Use the same uncapped five-official continuation in each arm. Leave NIST_RJ40 unset for the upstream five-task balancing score, or set it to 1 only to reproduce the earlier priority runs. All modes score the startup catalog through forced resets with success credit disabled during probes and restore the initial assignments. See [BALANCED.md](BALANCED.md) for the split event and replay audits. Only subsequent guided resets mix half the original adaptive scores with half the uniform distribution over the highest-scoring tenth of each task. The mixture preserves each task's current probability. The episode ratio is relative to the current adaptive sampler, which can evolve differently in the two runs. It does not target uniform validation starts. Test with the ordinary fixed bank and execution cap.

RISK_SUPPORT logs two sets of five task rows [steps, completed, failed], first outside the frozen high-risk proposal support, then inside it. Cutoff ties with positive proposal mass are included in full for this diagnostic. Divide failed by steps and multiply by 10,000 to track separation within each task over time. Check counts before interpreting sparse windows. Both arms log support. The control retains upstream permutation, so failed terminal appearances equal the failed count times the number of epochs (five here).

For later rounds each arm restores its own policy and optimizer via NIST_CONTINUE. Only in control mode, set NIST_CONTROL_PROBE_MODEL to the same-iteration guided checkpoint that supplied the classifier labels. Its digest verifies the frozen classifier source. The control only logs scores on its catalog. It retains ordinary sampling, unit ratios and upstream PPO. The guided arm still requires its own policy digest to match the classifier.

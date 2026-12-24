"""Report age-specific weight distributions and held-forward pooled binary risk diagnostics."""
from pathlib import Path
import json
import sys
from hashlib import sha256


def show(folder):
    data=json.loads((folder/'holdWeight4000.json').read_bytes())
    assert data['prior']==sha256((folder/'earlyAccess4000.json').read_bytes()).hexdigest()
    assert data['updates']==4000 and data['ages']==[8,16,24]
    assert data['methods']==['weighted_score','score_divided_by_weight_sq','initial_score']
    assert data['quantiles']==[.05,.25,.5,.75,.95]
    assert data['breaks']==[.1,.2,.4,.8,1.,1.5]
    print("""# 提前分裂能否抵消少开的新局

只看原道最终是否失败（安全失败或纯超时），用前半程拟合、后半程计分。两种打分保留出生权重平方时，8–15 步的估计收益仅略高于步数代价，24–31 步的余量较大。去掉权重平方后，三段都回不了本。**这里没有生成副本，数值只能筛查候选。** 实际应比较两条独立后续给出的梯度和消耗的仿真步。

## 前后分段核验

按 [提前检查](EARLY_ACCESS_CN.md) 的两次真实续训，在每个检查时刻分别对三个年龄段各自取前列，每卡上限为 20 和新空位数一半向下取整中的较小值。每格是单独重排的假设，不能同时占用这些名额。保留所有竞争者，统计时只留出生后有完整 350 步记录的开局。不同年龄段可重复遇到同一开局。

出生权重 w 为目标概率除以实际抽取概率。以 Y 表示最终失败，C 为原道总步数，机会成本率为每个新开局的 Var(wY) 除以平均局长。用后半程的成本率乘入选原道实际剩余步数，近似估计多走一路的代价。计算的是固定仿真步数下二值均值估计的边际收支，尚未计入耗时变化、完整分裂率或 PPO 的梯度结构。

先用出生时刻不晚于 63,650 步的入选原道拟合各格失败率，给最晚一局留足 350 步。从 64,000 步出生的开局开始计分。分别在每个年龄段和每条规则内按任务、初态风险档、确切年龄和 w 档统计，按 w² 加权。空格依次退回任务与初态风险档、全体。预测值记为 p̂。后段比值的分子为 Σw²(Y−p̂)²/2。如果状态给定后未来两路相互独立，且打分在动作前确定，分子的期望等于可省二值方差加上 Σw²(p−p̂)²/2，p 是真实条件失败率。**预测误差也会抬高比值，超过 1 不保证有净收益。**

另在全程同批估计。每格按 w² 加总失败和成功为 F 与 S，分子取各格 FS/[2(F+S)] 之和。粗格按任务和初态风险档，细格再按确切年龄、每千轮训练段和 w 档分开。档界为 0.1、0.2、0.4、0.8、1、1.5，等于边界时归入高档。真实风险在格内不均会使理论格均值估计偏乐观，同一批代入又会向下偏。三列各用对应时期的成本，均无置信界。w<0.4 只作分布描述。

|轨迹|检查步|排序依据|全程选中|w 中位数|w<0.4 占比|粗格比值|细格比值|后段计分|后段比值|
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k,label in [('head','单独学习'),('duration','时长校正')]:
        g=data['groups'][k]
        for age,parts in zip(data['ages'],g['grid'],strict=True):
            for rule,part in zip(('原分数','去掉 w²','初态风险'),parts,strict=True):
                q=part['all']
                f=q['forward']
                assert sum(q['hist'])==q['n'] and sum(f['levels'])==f['test']
                assert q['coarse']>=q['gain']-1.e-8
                assert abs(f['opportunity']-f['cost']*g['late_rate'])<1.e-8
                u=q['opportunity']
                print(f"|{label}|{age}–{age+7}|{rule}|{q['n']:,}|{q['percentiles'][2]:.3f}|{q['cutoff']/q['n']:.3%}|{q['coarse']/u:.3f}|{q['gain']/u:.3f}|{f['test']:,}|{f['estimate']/f['opportunity']:.3f}|")
    print("""
## 初态风险最高 1% 的开局

在 262,144 个初态上统一按首帧风险分档，最高档含边界同分者。这里只看移除 w² 后排在前列、又属于该档的开局。高风险局在重采样时已被多抽，权重较小。

|轨迹|检查步|入选高风险局|w 第 5 / 50 / 95 百分位|w<0.4 占比|细格比值|后段比值|
|---|---:|---:|---|---:|---:|---:|""")
    for k,label in [('head','单独学习'),('duration','时长校正')]:
        for age,parts in zip(data['ages'],data['groups'][k]['grid'],strict=True):
            q=parts[1]['high']
            f=q['forward']
            v=' / '.join(f'{x:.3f}' for x in q['percentiles'][::2])
            print(f"|{label}|{age}–{age+7}|{q['n']:,}|{v}|{q['cutoff']/q['n']:.2%}|{q['gain']/q['opportunity']:.3f}|{f['estimate']/f['opportunity']:.3f}|")
    print("""
复算见 [脚本](weight_access.py)、[边界测试](test_weight_access.py)、[36 轮短测](holdWeight36.json) 和 [4,000 轮汇总](holdWeight4000.json)。每格保留样本量、回退次数、成本、失败权重、直方图与分位数。""")


if __name__=='__main__':
    show(Path(sys.argv[1]))

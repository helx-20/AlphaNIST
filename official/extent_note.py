"""Exploratory coverage and inference. Distinguish sampled from fully observed ranks."""
from pathlib import Path
import json,sys
from math import isclose
import numpy as np
from extent_report import PROOF,NAMES,METHODS,analyze
from freeze_report import sha


def view(row):
    a,b=row['joint']
    return f"{row['value']:+.3%} [{a:+.3%}, {b:+.3%}]"


def render(root):
    raw=json.loads((root/'forkExtent76.json').read_bytes())
    assert raw['proof']==sha(root/'head76formal.json')==PROOF and raw['boundary_ties']==[0]*6
    orig=json.loads((root/'head76formal.json').read_bytes())
    base=orig['statistics']['comparisons']['all']['head']['net']
    data=np.asarray(raw['batch'])
    stats=analyze(data,base)
    assert raw['stats']['family']==17 and stats['family']==17
    for m in METHODS:
        for k in NAMES:
            for j in ('added','total'):
                a=stats['comparisons'][m][k][j]
                b=raw['stats']['comparisons'][m][k][j]
                assert isclose(a['value'],b['value'],abs_tol=1.e-12)
                np.testing.assert_allclose(a['joint'],b['joint'],atol=1.e-12)
    r=raw['total']['25-48']
    print('# 分裂名额从 24 增到 48 或 96，会进一步降低方差吗\n')
    print('**目前无法确定。** 25–48 名的候选共 3,072 个。除去其他规则必测的 491 个，随机名单额外覆盖 104 个。按权重集中程度折算，相当于约 37 个等权记录。继续扩到 96 的增量也没有分辨清楚。')
    assert (r['total'],r['certain'],r['extra'],round(r['effective']))==(3072,491,104,37)
    print('\n这是复用[冻结试验](FORK_HEAD_RESULT_CN.md)的探索性估计。排名由原学习模型在分裂前给出，每张卡只在一个时刻选一次。前 24 名逐对测过，后面的排名只能借助随机抽样。分裂后是否一成一败不用于选择。')
    print('\n## 看到了多少实际后缀\n')
    print('每个时点各有 16 个双卡批次，共 128 份候选表。在每份表中按原学习打分排序，同时利用另外两种打分的前 24 名。三种打分都取不到的来源，只在原随机组抽中时才有双路记录。随机组从仍在首局的 N 个候选中不放回抽取 24 个。')
    print('\n| 名次 | 候选 | 必测 | 随机期望额外 | 随机实际额外 | 权重折算数 | 实测覆盖 | 最大放大倍数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k in NAMES:
        z=raw['total'][k]
        eff=f"{z['effective']:.1f}" if z['effective'] else '—'
        mx=f"{z['maximum']:.1f}" if z['maximum'] else '—'
        print(f"| {k} | {z['total']:,} | {z['certain']:,} | {z['extra_mean']:.1f} | {z['extra']:,} | {eff} | {z['covered']:.1%} | {mx} |")
    print('\n权重折算数只对随机新增的记录计算，为权重和的平方除以平方和，不等于独立批次数。每个名次只对应一个来源，重合时只记一次。')
    print('\n| 选源时已执行步数 | 25–48 名候选 | 必测 | 期望随机新增 | 实际随机新增 |')
    print('|---|---:|---:|---:|---:|')
    for t,y in raw['by_age'].items():
        z=y['25-48']
        print(f"| {t} | {z['total']} | {z['certain']} | {z['extra_mean']:.2f} | {z['extra']} |")
    print('\n32 步时只有 5 个随机新增，64 步时也只有 6 个。后期候选少，单个来源容易入选。四个时点合起来有 104 个，不能当作每个时点都覆盖充分。')
    print('\n## 按实际步数计成本\n')
    print('以不分裂的单位预算方差为分母。负数表示节省。新增列为在上一档基础上继续增加本档的净变化，累计列为从零开始增加到本档末尾的净变化。最后一档相当于把所有仍在首局的候选都分一次，只作边界检查。')
    print('\n| 排名 | 直接加权新增 | 预测加残差新增 | 直接加权累计 | 预测加残差累计 |')
    print('|---|---:|---:|---:|---:|')
    h=raw['stats']['comparisons']
    for k in NAMES:
        print('| '+k+' | '+' | '.join(view(h[m][k][mtr]) for mtr in ('added','total') for m in METHODS)+' |')
    print('\n两种方法都显示从 96 增到 192 的方差成本增加。25–48 名这一档，去掉任意一个双卡批次再按时点等权汇总，直接加权的点估计可改变符号。预测加残差也未缩窄这一档的区间。不能从更宽档的结果推回 25–48 名。')
    for m in METHODS:
        assert h[m]['97-192']['added']['joint'][0]>0
    lo,hi=h['weighted']['25-48']['added']['leave_one']
    assert lo<0<hi
    print('\n## 估计方法与限制\n')
    print('目标名单按分裂前的分数排序，并列时按道号。核查了学习打分的 24、48、96、192 名边界，以及另两种规则的 24 名边界，均未出现跨界同分。若刚好有并列，只将整组都能进入原前 24 名的来源视为必测。')
    print('\n在每个卡批和排名档内，实际额外步数和方差节省量分别记为 y。必测集合的 y 直接求和。剩余部分用两种估计。')
    print('\n1. 随机抽中时乘 N/24，再求和。')
    print('2. 加上所有剩余候选的固定预测总量，再对随机抽中的实测减预测之差乘 N/24。收益预测已乘开局重要性权重平方。时长使用预测步数，不使用排名分母的 8 步下限。')
    print('\n若给定名单时潜在后缀固定，且随机顺序独立于这些结果，这两个总量估计的期望都等于目标。把它们代入 (C+d)(V−G)/(CV)−1 时，仍须考虑额外步数 d 与收益 G 的抽样协方差。每卡在 24 个位置内对累计档计算两个残差的样本协方差 s，必测或档外的位置置零。直接加权相当于预测全为零。将各卡批 N(N−24)s/24 求和，除以 (128×3,840)²，再除以 CV，加回原式。增量用相邻累计值相减。')
    c=max(abs(row['correction']) for lines in h.values() for row in lines.values())
    print(f'\n本次该修正最大为基准的 {c:.6%}。它只校正固定候选总量中的乘积，未消除参照量 C、V 的估计误差、换道造成的后缀变化或并行仿真间的依赖。')
    print('\n四个时点各自按双卡批次配对重抽 10,000 次，用最大标准化偏差给 17 个不同对照的近似同时 95% 区间。前 24 名完整观测，两种估计和累计、增量都相同，只算一项。其他四档各算两种估计的累计与新增。稀疏样本重抽不能创造未见的极端结果，区间只作探索。连续训练受自然重置空位限制，不能按此表直接定副本数。')
    print('\n[汇总与逐批估计](forkExtent76.json) · [排名](fork_range.py) · [估计量](fork_extent.py) · [复核](extent_report.py) · [穷举测试](test_fork_extent.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]))

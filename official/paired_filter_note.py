"""Summarize the conditional opportunity, with no inference about a newly trained policy."""
import hashlib
from pathlib import Path
import sys,json
import numpy as np
from paired_filter import before,net_cost,TYPES

LABEL=('保留全部','随机保留一半','原分数保留一半','按预计每步收益','按预计净收益')


def read(root):
    out=json.loads((root/'filterLedger4000.json').read_bytes())
    assert out['updates']==4000
    assert hashlib.sha256((root/'renewBinary4000.json').read_bytes()).hexdigest()==out['binary']
    n=0
    for g in out['groups'].values():
        n+=sum(r['fit']['selected'] for r in g['sources'])
        pooled=g['pooled']
        rows=pooled['rows']
        assert tuple(rows)==TYPES
        assert g['pre']['roots'] and g['test']['roots']
        v,c=before(g['test'])
        for k,r in rows.items():
            for fld in ('n','d','g','different','copy','cross','cov'):
                np.testing.assert_allclose(sum(card['rows'][k][fld] for card in g['cards']),r[fld],rtol=1.e-9,atol=1.e-7)
            np.testing.assert_allclose(net_cost(v,c,r['d'],r['g'],r['cov']),r['adjusted'],atol=1.e-12)
            assert r['missing']<=r['thin']<=r['n']
        assert 2*rows['random']['n']+pooled['odd']==rows['all']['n']
    assert n==out['model']['total']==sum(out['model']['counts'])
    return out


def render(root):
    a=read(root)
    print('# 连续训练已经选出的分裂来源，哪些值得保留？\n')
    print(f"用 72,000–74,000 轮两条训练合计 {a['model']['total']:,} 对分支学习两路成败不同的概率和剩余时间。在 74,000–76,000 轮分开验证。只在训练中实际分过的同卡、同时刻名单里做删减。没有拿新策略、未入选状态或测试库来拟合。\n")
    print('## 能从已录制的两路结果算出什么\n')
    print('以估计加权失败率为例。若原道和副本一成一败，把两路都保留比随机留下其中一路少了 w²/4 的条件方差分子。若两路终局相同，这一项为零。w 是开局时的目标概率除以抽取概率。多走的步数取两路从分裂至结束的步数平均。一个来源的实际副本道号固定，按实际副本道另计跨 32 步段的占用。\n')
    print('V 是所有合格开局只保留一路时，以加权失败率为中心的加权残差平方和。C 为相应总步数。D 和 G 为保留分支的额外步数和条件方差分子节省量。报告 (C+D)(V−G)/(CV)−1，负数有利。每万步节省量为 10,000G/D。每行都使用该训练后半段的同一参照，不能跨训练当成随机试验直接相减。\n')
    print('## 在相同名单里保留一半\n')
    print('同次名单有 n 对时保留 ⌊n/2⌋ 对。随机组每对入选概率为 ⌊n/2⌋/n，表中列期望数量和步数。计算乘积时也计入同次无放回抽样下 D、G 的协方差。不同卡次假定独立抽签。每万步一列用两项期望之比。\n')
    for name,label in [('head','学习打分训练'),('duration','时长校正训练')]:
        group=a['groups'][name]
        h=group['pooled']
        r=h['rows']
        print('### '+label+'\n')
        print(f"后半段有 {group['test']['roots']:,} 个合格开局，整张名单可用的决策有 {h['available']:,} 次，其中 {h['odd']:,} 次原名额为奇数。共保留 {h['units']:,} 对作删减比较。另有 {group['test']['split']-h['units']:,} 对虽在有效出生窗口，但同次有其他来源越界，不进入选择。\n")
        print('| 做法 | 入选对数 | 一成一败 | 额外步数 | 每万步节省量 | 副本跨段步数 | 计入成本后变化 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for k,alias in zip(TYPES,LABEL,strict=True):
            b=r[k]
            print(f"| {alias} | {b['n']:,} | {b['different']:,.1f} | {b['d']:,.1f} | {b['per10k']:.4f} | {b['cross']:,.1f} | {b['adjusted']:+.4%} |")
        print('\n| 做法 | 方差分子节省比例 | 步数开销 | 与原半数重合 | 拟合格少于 32 对 | 卡组内第 1 卡变化 | 第 2 卡变化 |')
        print('|---|---:|---:|---:|---:|---:|---:|')
        for k,alias in list(zip(TYPES,LABEL,strict=True))[1:]:
            q=r[k]
            u,v=[card['rows'][k]['adjusted'] for card in group['cards']]
            print(f"| {alias} | {q['share']:.4%} | {q['overhead']:.4%} | {q['overlap_original']/q['n']:.2%} | {q['thin']/q['n']:.2%} | {u:+.4%} | {v:+.4%} |")
        print()

    print('## 排序信号来自哪里\n')
    print('拟合和验证都用同一份 72,000 轮的分裂网络给出的失败风险，以及当时的价值估计和开局年龄。按拟合半段的分位数分为 12 × 8 × 4 格，同一风险档均值作 64 对先验。分别估算两路一成一败的概率 r 和平均剩余步数 d。开局抽样网络在中途更新，权重按各局出生时的表逐条核回。分数并列时按原道号从小到大取。\n')
    print('原分数来自各自训练的实际排序量。新的每步收益分数为 w²r/(4d)，净收益分数为 w²r/4 − λd。λ 取该训练前半段的 V/C，后半段保持不变。每半段排除最后不足 350 步的新开局。名单里若有一个来源不满足条件，整张名单退出比较。跨段步数从所在 32 步段结束起算，直到该副本自己的首次终止。\n')
    print('## 怎么看这个结果\n')
    for name,label in [('head','学习打分'),('duration','时长校正')]:
        t=a['groups'][name]['pooled']['rows']
        new,orig=t['mismatch'],t['original']
        print(f"在{label}的实际名单里，按预计每步收益保留一半，相比原分数保留一半，一成一败的对数变化 {new['different']-orig['different']:+,.0f}，额外步数变化 {new['d']/orig['d']-1:+.1%}，计入成本后方差指标变化 {100*(new['adjusted']-orig['adjusted']):+.4f} 个百分点。")
        print()
    print('两条训练里，针对二值结果学习排序都提高了每万步节省量。时长校正组中，一成一败的对数虽少，节约的模拟步数足以抵消。两张卡共用策略及训练数据，分卡结果只查方向。没有独立训练重复，也没有估计时间相关性造成的不确定性。\n')
    print('这里假设在已经记录的分支上删减，固定其余轨迹、权重和价值估计。真实分裂会改变后续遇到的状态、可用道和策略。成败相同的两条路也可能产生不同的梯度。因此这些数只衡量失败率估计的机会，不证明 PPO 的梯度方差或策略成功率有同样变化。\n')
    print('数据见 [后半段汇总及拟合表](filterLedger4000.json)、[全程二值结果](RENEW_BINARY4000_CN.md) 和 [实际分裂规则](RENEW_DESIGN_CN.md)。')


if __name__=='__main__':
    render(Path(sys.argv[1]))

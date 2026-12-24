"""Render coin variance conditional on paired observed endpoints."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from renew_binary import finish,total,METHODS,TASKS


NAMES=dict(plain='不分裂',duration='时长校正',head='学习打分')


def read(root,n):
    x=json.loads((root/f'renewBinary{n}.json').read_bytes())
    assert x['updates']==n and x['margin']==350 and x['tasks']==TASKS
    old=json.loads((root/f'renewFailures{n}.json').read_bytes())
    out=x['groups']
    for k,stem in METHODS.items():
        r=out[k]
        p=root/(stem+'S74U'+str(n)+'.json')
        if p.exists():
            assert sha256(p.read_bytes()).hexdigest()==r['proof']
        assert r['proof']==old['groups'][k]['receipt']
        o=old['groups'][k]['total']
        assert r['all']['roots']<=o['acted'] and r['all']['split']<=o['selected']
        assert r['all']['raw']<=o['raw'] and r['all']['actual_copy']<=o['steps']
        for i,pair in enumerate(zip(*(h['tasks'] for h in r['ranks']),strict=True)):
            assert total(pair)==r['tasks'][i]
        full=finish(total(r['tasks']))
        assert full==r['all']
        for i,pair in enumerate(zip(*(h['periods'] for h in r['ranks']),strict=True)):
            assert finish(total(pair))==r['periods'][i]
        for a in ('plain','normalized'):
            z=full[a]
            np.testing.assert_allclose(z['coin'],z['single']-z['paired'],atol=1.e-20)
            assert np.isclose(z['saved'],z['coin']/z['single'])
            assert np.isclose(z['cost_adjusted'],(1+full['overhead'])*(1-z['saved'])-1)
    return out


def stats(q):
    return ' | '.join(f"{100*x:.3f}%" for x in (q['overhead'],q['min_saved'],q['normalized']['saved']))+f" | {100*q['normalized']['cost_adjusted']:+.3f}% | {100*q['plain']['cost_adjusted']:+.3f}%"


def render(root,n):
    out=read(root,n)
    trial='流程短测' if n==36 else '开熵续训'
    print(f'# 两路平均能为失败率估计节省多少方差？{n:,} 轮{trial}\n')
    for m in ('duration','head'):
        q=out[m]['all']
        z=q['normalized']
        print(f"{NAMES[m]}的 {q['split']:,} 个分裂开局中，{q['opposite']:,} 个一成一败，占 {100*q['opposite']/q['split']:.2f}%。把两路都用上，按开局权重和归一化的失败率估计少了 {100*z['saved']:.3f}% 的单路方差。把多走的步数也计入后，独立开局近似下的方差变化为 {100*z['cost_adjusted']:+.3f}%。\n")
    if n==36:
        print('这里只核对短测的记账和公式，样本少且只覆盖训练开头，不能据此排列分裂方法。')
    print('比较发生在每组自己的已观测开局内。只有两路结局不同，平均这两个二值标签才比随机保留一个多提供信息。两路都成功也可能产生不同的动作和策略梯度，因此这些数值不能推断 PPO 更新的效果。')
    print('\n## 用完整开局做一次公平抽签\n')
    print('两卡一起按开局时刻截取，余下至少 350 步才纳入。排除刚重置就让给副本、没有执行第一步的开局。一条开局最多分裂一次。对照为从每个分裂开局独立等概率保留原道或副本之一，未分裂开局照旧。直接计算所有可能抽签的方差，无需再抽样。')
    print('\n| 训练 | 完整开局 | 分裂 | 两路都失败 | 一成一败 | 两路都成功 | 实际副本步数 | 相对随机留一路多走的期望步数 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m,title in NAMES.items():
        t=out[m]['all']
        print(f"| {title} | {t['roots']:,} | {t['split']:,} | {t['both']:,} | {t['opposite']:,} | {t['split']-t['both']-t['opposite']:,} | {t['actual_copy']:,} | {t['extra']:,.1f} |")
    print(r"""
记 $w_i$ 为开局当时的目标概率除以抽样概率，全程沿用出生表。两路平均失败标签 $h_i=(A_i+B_i)/2$，未分裂局用自身标签。普通重要性抽样取 $D=N$，自归一化取 $D=\sum_i w_i$，二者都用全部入选的完整开局。固定这批轨迹，随机只保留一路给 $\sum_i w_i h_i/D$ 增加的条件方差精确为

$$
L=\frac{1}{4D^2}\sum_i w_i^2\,1\{h_i=1/2\}.
$$

与随机只留一路相比，额外成本为两条后缀步数均值之和，前缀只算一次。实际副本步数直接按副本道统计，两者可能不同。

| 训练 | 自归一化失败率 | 普通加权失败率 | 自归一化的抽签方差 | 普通加权的抽签方差 |
|---|---:|---:|---:|---:|""")
    for m,title in NAMES.items():
        a,b=out[m]['all']['normalized'],out[m]['all']['plain']
        print(f"| {title} | {100*a['mean']:.4f}% | {100*b['mean']:.4f}% | {a['coin']:.6g} | {b['coin']:.6g} |")
    print(r"""
## 计入少开新局的成本

下表进一步假设开局相互独立，能把省下的步数按这批开局的平均成本转化为同分布新局。自归一化时，记 $\mu=\sum_i w_ih_i/D$，用 $P=\sum_i w_i^2(h_i-\mu)^2/D^2$ 估计双路平均的一阶方差。普通加权时改用 $P=\sum_i(w_ih_i-\mu)^2/N^2$。单路估计取 $P+L$，中心固定在两路均值。只对有实际分裂的开局抽签。

设多走步数占单路期望总步数的比例为 $x$，收支平衡所需的方差降幅为 $x/(1+x)$，同预算方差变化估计为

$$
(1+x)\frac{P}{P+L}-1.
$$

负值表示节省。全段和分段各自使用自己的开局、权重、分母和中心。只有 $L$ 是固定开局与端点后的精确抽签方差。训练中策略随时间变化，借道存在相互影响，折算成固定预算后的结果仅供诊断。
""")
    print('| 训练 | 出生区间 | 额外成本 | 所需降幅 | 自归一化估计降幅 | 同预算变化，自归一化 | 同预算变化，普通加权 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for m,title in NAMES.items():
        r=out[m]
        print(f"| {title} | 全段 | "+stats(r['all'])+' |')
        if n==4000 and m!='plain':
            for i,q in enumerate(r['periods']):
                print(f"| {title} | 第 {i+1} 千轮 | "+stats(q)+' |')
    if n==4000:
        print('\n分段按开局时刻分，每段 32,000 个模拟步。只在全段末尾留足 350 步。跨段开局的所有结果归入出生段。')
    print('\n## 哪些任务贡献了抽签方差\n')
    print('同一训练组内按一成一败开局的权重平方和分摊。任务占比只描述该组的抽签方差。')
    print('\n| 训练 | 任务 | 分裂 | 一成一败 | 权重平方和 | 组内占比 | 额外步数 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for m in ('duration','head'):
        r=out[m]
        for task,v in zip(TASKS,r['tasks'],strict=True):
            y=v['opposite_w2']
            part=f"{100*y/r['all']['opposite_w2']:.2f}%" if r['all']['opposite_w2'] else '—'
            print(f"| {NAMES[m]} | {task} | {v['split']:,} | {v['opposite']:,} | {y:,.2f} | {part} | {v['extra']:,.1f} |")
    print(f"\n[汇总](renewBinary{n}.json) · [实际开局](RENEW_FAILURES{n}_CN.md) · [程序](renew_binary.py) · [抽签穷举与边界测试](test_renew_binary.py)")


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))

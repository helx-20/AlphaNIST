"""Recalculate every fitted mixture and blocked draw before emitting the diagnostic."""
import json,sys
from pathlib import Path
import numpy as np
from fork_mixture_stats import run,PAIRS,AXES,digest

PIN="2f3c4e8b87755db027d87c24bfbac0f52f26f51c909446dbb7d1dde29b93fac7"
LAWS=dict(current="原风险",ten="十档",slot="逐槽")
NAMES=dict(n="不分裂，原占比",u="不分裂，无分裂解",f="分裂，原占比",d="分裂，保步数",
           r="分裂，修正分裂",b="分裂，含分裂解",p="分裂，无分裂解")
TASKS=("大齿轮","16 mm 销","12 mm 销","8 mm 杆","RJ45")
COMPARE=("保步数减原占比，都分裂","修正分裂减原占比，都分裂","含分裂解减原占比，都分裂",
         "无分裂解减原占比，都不分裂","含分裂解减无分裂解，都分裂","各用各的解，分裂减不分裂")


def pct(x,sign=True):
    n=6 if abs(x)<.00001 else 3
    if abs(x)<5.e-14:
        return "0"
    return (f'{x*100:+.{n}f}' if sign else f'{x*100:.{n}f}')


def fmt(item):
    v=item['value']
    j=item['joint']
    return (pct(v)+' ['+ ', '.join(pct(u) for u in j)+']' if j is not None else pct(v)+'（退化）')


def render(d):
    assert list(d['arms'])==list(LAWS) and d['family']==36
    y=d['arms']['slot']
    t=d['arms']['ten']
    change=y['rows']['b-f']
    alt=y['rows']['b-p']
    assert change['raw']['joint'][0]<0<change['raw']['joint'][1] and change['adam']['joint'][0]>0
    assert t['rows']['b-f']['raw']['joint'][0]<0<t['rows']['b-f']['raw']['joint'][1]
    assert all(v['joint'][1]<0 for v in alt.values())
    print('# 分裂后重调任务占比，能否进一步降低方差\n')
    print('**暂时保留逐槽表原有的任务占比。** 在后两段记录上，加分裂后再用第一段拟合的任务占比，'
          f'原始梯度方差变化为 {fmt(change["raw"])}%，固定 Adam 分母后为 {fmt(change["adam"])}%。'
          '原始梯度未分出改善，固定分母下方差反而增加。\n')
    print('比较基准会改变判断。逐槽表上，两边都分裂时，用含分裂解比用无分裂解好，'
          f'原始梯度方差变化为 {fmt(alt["raw"])}%。但这两个解都改动了占比。上面直接以现有占比为基准，'
          '更贴近是否要改表的问题。\n')
    print('## 用第一段估计，后两段检验\n')
    print('固定 72 千轮策略，每卡每次上限 32 份。每表第一段 96 批用来拟合，另外 192 批不改系数。'
          '三张表都保留每个初态至少半份均匀概率。把其他任务的入选竞争、梯度中心和同任务内每类开局的分裂规律固定后，'
          '按新频率换算成本和权重。真实重排后，这些条件都可能改变。\n')
    print('单位是同一张表原占比、不分裂的方差百分比。负值表示降低。两种尺度都用原始梯度选出的占比。'
          '“无分裂解”只根据参照开局得到，“含分裂解”还计副本成本和两路梯度差。'
          '“保步数”按第一段副本占用修正，“修正分裂”只修正分裂前后相对变化。\n')
    for k,name in LAWS.items():
        z=d['arms'][k]
        print(f'### {name}表\n')
        print(f'参照开局 {z["nref"]:,} 个，候选开局 {z["births"]:,} 个。\n')
        print('|比较|原始梯度及同时 95% 区间|固定分母及同时 95% 区间|\n|---|---:|---:|')
        for label,pair in zip(COMPARE,PAIRS,strict=True):
            r=z['rows']['-'.join(pair)]
            print('|'+label+'|'+'|'.join(fmt(r[q]) for q in AXES)+'|')
        print()
    v=y['diagnostics']
    print('## 能否保住 RJ45 的步数\n')
    print(f'逐槽表上，RJ45 的步数占比从不分裂的 {v["n"]["weight"][4]*100:.3f}% 降到分裂的 {v["f"]["weight"][4]*100:.3f}%。'
          f'用保步数规则换算为 {v["d"]["weight"][4]*100:.3f}%。'
          '该规则让步数回到原有比例，但没有检验它对成功率的影响。\n')
    print('“RJ45 方差项变化”把 RJ45 原始方差项乘以总成本，再减去同表原占比不分裂的对应项，分母仍是该表不分裂总方差。'
          '成本列是每次开局的预计总步数。每万步的副本数可能变化，属于固定条件分布的推算。\n')
    print('|开局表|配置|RJ45 步数占比|RJ45 方差项变化|总成本|每万步副本数|\n|---|---|---:|---:|---:|---:|')
    for k,name in LAWS.items():
        for tag,label in NAMES.items():
            r=d['arms'][k]['diagnostics'][tag]
            print(f'|{name}|{label}|{r["weight"][4]*100:.3f}%|{pct(r["rj"][0])}%|{r["cost"]:.3f}|{r["copies"]:.3f}|')
    print('\n## 每个任务的开局占比\n')
    print('分裂和不分裂共用原占比。无分裂解用于两种情形。最低概率按均匀开局的倍数列出。\n')
    print('|表|占比规则|'+ '|'.join(TASKS)+'|最低倍数|触底任务|')
    print('|---|---|'+'---:|'*6+'---|')
    for key,name in LAWS.items():
        z=d['arms'][key]
        for role,label in zip(['n','d','r','b','u'],['原占比','保步数','修正分裂','含分裂解','无分裂解'],strict=True):
            r=z['diagnostics'][role]
            row=[name,label]+[f'{100*x:.4f}%' for x in r['mass']]+[f'{r["min_nq"]:.7f}','、'.join(TASKS[i] for i in r['clipped']) or '无']
            print('|'+'|'.join(row)+'|')
    print('\n## 为什么原风险表几乎没法直接调占比\n')
    print('原风险表五个任务内部都已经有开局贴近概率下限。要把整个任务的概率一起调低，首先会受这些开局限制。'
          '以下仅用第一段，拿同一段、同样是否分裂的原占比作分母。无下限解只用来解释限制。\n')
    print('|表|第一段拟合|无下限的变化|无下限解符合下限|保留下限的变化|\n|---|---|---:|---|---:|')
    for k,name in LAWS.items():
        for role,label in [('plain','不分裂'),('both','分裂')]:
            r=d['arms'][k]['train']['bound'][role]
            valid='是' if r['feasible'] else '否'
            print(f'|{name}|{label}|{pct(r["open"])}%|{valid}|{pct(r["limit"])}%|')
    print(f'\n每次在后两段各自重抽 96 个双卡批，段内各方法共用抽样。种子 {d["seed"]}，共 {d["draws"]:,} 次。'
          f'36 项中 {d["valid"]} 项有可区分的重抽误差，最大标准化绝对偏差的 95% 分位为 {d["critical"]:.5f}。'
          '两项退化值来自原风险表两种解在同一组任务触底，换算结果相同。'
          '部分输入此前已用于其他分析，属于事后检查。区间只覆盖留出段抽样波动。\n')
    print('[计算约定](FORK_MIXTURE_CN.md) · [全表概率摘要](shareMargins76.json) · [拟合及留出结果](forkMixture76.json) · '
          '[约束优化](fork_mixture.py) · [重抽](fork_mixture_stats.py) · [原分项](TASK_CREDIT_CN.md)')


if __name__=='__main__':
    folder=Path(sys.argv[1])
    f=folder/'forkMixture76.json'
    assert digest(f)==PIN
    record=json.loads(f.read_bytes())
    assert run(folder)==record
    render(record)

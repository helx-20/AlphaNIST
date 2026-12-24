"""Render fixed risk bands without using any data-dependent pass/fail threshold."""
from pathlib import Path
import json
import sys
import numpy as np

from fixed_five import STAMP
from global_diversity import TITLES
from score_bands import GROUPS,ARCHIVE,digest


def read(folder,r):
    path=folder/f'scoreBands63r{r}.json'
    record=folder/('catalog59.json' if not r else f'replicaRound{r}.json')
    data=json.loads(path.read_bytes())
    ref=json.loads(record.read_bytes())
    lock=folder/'replicaChoice63.json'
    assert data['choice']==digest(lock) and data['method']==json.loads(lock.read_bytes())['selected']=='flowplain'
    assert data['report']==digest(record) and data['round']==r and data['at']==59000
    assert data['manifest']==ref['manifest']==STAMP and data['reps']==5000
    assert data['proof']['archive']==ARCHIVE==digest(folder/'routeTest64-flowplain59.json')
    assert tuple(data['groups'])==GROUPS
    if r:
        net=[v['net'] for v in ref['effect']['pairs']]
        expected=ref['effect']['ci']['macro']['interval']
        assert ref['seeds']==data['seeds']
    else:
        entry=ref['pairs']['flowplain_minus_flatplain']['outcomes']['clean']
        net=[entry['net']]
        expected=entry['macro']['interval']
        assert data['seeds']==[66]
    assert net==data['net'] and data['overall']['net']==np.mean(net)
    np.testing.assert_allclose(data['ci_pp'],expected,rtol=0,atol=1.e-10)
    for k,g in data['groups'].items():
        a,b=g['high'],g['other']
        assert np.allclose([a['n'],b['n']],[10240,92160])
        assert data['proof']['groups'][k]['mass']==a['mass']
        np.testing.assert_allclose(a['net'],np.mean([p[k]['net'] for p in data['individual_high']]))
        for name in set(a)-{'per_10k'}:
            np.testing.assert_allclose(np.add(a[name],b[name]),data['overall'][name],rtol=0,atol=1.e-8)
        assert abs(g['uniform_share']-a['uniform_fail']/data['overall']['uniform_fail'])<1.e-10
        for v in (a,b):
            assert abs(v['won']-v['lost']-v['net'])<1.e-8
            assert abs(v['uniform_fail']-v['selected_fail']-v['net'])<1.e-8
            assert abs(v['per_10k']-v['net']*10000/v['n'])<1.e-8
            assert abs(sum(v['by_task'])-v['net'])<1.e-8
        assert abs(a['per_10k']-b['per_10k']-g['difference'])<1.e-8
    return data


def count(x,sign=False):
    x=round(x,2)
    t=f'{x:+,.2f}' if sign else f'{x:,.2f}'
    return t.rstrip('0').rstrip('.').replace('-','−')


def span(ci):
    return f'[{ci[0]:+.1f}, {ci[1]:+.1f}]'.replace('-','−')


def show(d):
    r=d['round']
    intro=f'第 {r} 轮换种子复核' if r else '筛选训练'
    seeds='、'.join(f'{s}/{s+1}' for s in d['seeds'])
    print(f'## {intro}（{seeds}）\n')
    if r:
        print('以下数量是两对训练各自计数后的平均，不包含筛选训练。')
        for v,s,n in zip(d['individual_high'],d['seeds'],d['net'],strict=True):
            print(f'{s}/{s+1} 全库净增 {count(n,True)} 局，其中混排前 10% 净增 {count(v["global"]["net"],True)} 局。')
        print()
    print('| 分组方式 | 区间 | 均匀组失败 | 入选组失败 | 赢 | 输 | 净成功变化 | 每万局净增及 95% 区间 | 失败相对减少 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    names=dict(global_='五任务混排',by_task='各任务内排序')
    names['global']=names.pop('global_')
    for key,g in d['groups'].items():
        for label,item in [('最高 10%','high'),('其余 90%','other')]:
            v=g[item]
            a=[count(v[k]) for k in ('uniform_fail','selected_fail','won','lost')]
            extra='—' if v['uniform_fail']==0 else f'{v["net"]/v["uniform_fail"]:+.2%}'
            print(f'| {names[key]} | {label} | '+' | '.join(a)+f' | {count(v["net"],True)} | '
                  f'{v["per_10k"]:+.1f} {span(g["ci_"+item])} | {extra} |')
    print()
    for key,g in d['groups'].items():
        print(f'{names[key]}时，前 10% 包含均匀组全部失败的 {g["uniform_share"]:.2%}。'
              f'高分段与其余部分每万局净增之差为 {g["difference"]:+.1f} 局，'
              f'配对 95% 区间为 {span(g["ci_difference"])}。\n')
    print('| 混排前 10% | 高分局数 | 均匀组失败 | 入选组失败 | 高分段净成功变化 | 其余部分净成功变化 |')
    print('|---|---:|---:|---:|---:|---:|')
    v=d['groups']['global']
    h=v['high']
    for i,t in enumerate(TITLES):
        print(f'| {t} | {count(h["mass"][i])} | {count(h["uniform_by_task"][i])} | {count(h["selected_by_task"][i])} | '
              f'{count(h["by_task"][i],True)} | {count(v["other"]["by_task"][i],True)} |')
    print(f'\n[该轮分组统计](scoreBands63r{r}.json)\n')


def render(folder,last):
    assert last in (0,1,2)
    data=[read(folder,r) for r in range(last+1)]
    assert all(v['proof']==data[0]['proof'] for v in data)
    g=data[0]['groups']['global']
    print('# 首帧风险较高的场景多成功了多少局？\n')
    if last:
        u=data[-1]
        h=u['groups']['global']
        print(f'第 {last} 轮换种子复核中，两组配对训练在第 59,000 轮平均每 102,400 局相对均匀 PPO 的成功局数变化为 '
              f'{count(u["overall"]["net"],True)} 局。按训练前的首帧风险混排，最高 10% 的净变化为 '
              f'{count(h["high"]["net"],True)} 局，其余 90% 为 {count(h["other"]["net"],True)} 局。'
              '这个分组只用于解释差异，[全库复核](FRESH_CN.md)仍按原定规则判定。\n')
    print(f'第 59,000 轮筛选中，更新两次 criticality、不分裂的单策略比同预算均匀 PPO 多成功 '
          f'{count(data[0]["overall"]["net"])} 局。其中首帧风险最高的 10,240 局净增 {count(g["high"]["net"])} 局，'
          f'其余 92,160 局净增 {count(g["other"]["net"])} 局。'
          '单看这次筛选，两段每万局净增之差的区间包含零。\n')
    assert g['ci_difference'][0]<0<g['ci_difference'][1]
    print('用训练开始前已有的分类器给五库首帧排序。分数来自两次存档，逐局核过初始观测、初态槽和分数一致。'
          '统计只使用全程执行各自新策略的原始成绩。分组不改变动作和训练，也不参与模型选择。\n')
    print('每张表每项任务 4,096 局。先将 102,400 局混排，再以每项任务分别取最高 10% 作对照。'
          '边界同分按比例均摊，分母分别固定为 10,240 和 92,160 局。'
          '赢表示均匀组失败、入选组成功，输则相反。失败相对减少按净增成功数除以同段均匀组失败数，仅列点估计。'
          '每万局净增按该段全部局数折算。\n')
    for d in reversed(data):
        show(d)
    print('各段固定原始分组权重，每张表、每项任务内按初态槽共同重抽 5,000 次。'
          '每次先恢复各表各任务的等权，再重算段内分母、每万局差值及两段差值之差。'
          '区间是逐项描述，未校正筛选或多重比较，也不覆盖重新训练的波动。'
          '分组使用旧分类器的首帧分数，不代表训练后期每次更新的采样概率。')
    print('\n[筛选](CATALOG_RANK_CN.md) · [配对计算](score_bands.py) · [同分与重抽测试](test_score_bands.py)')


if __name__=='__main__':
    render(Path(sys.argv[1]),int(sys.argv[2]))

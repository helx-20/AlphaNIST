"""Reproduce the four-way ablation from aggregated outcome and path costs."""
import json
from pathlib import Path
import sys
import numpy as np
from grow_four import present,WINDOWS
from grow_family_note import LABELS


def review(root):
    d=json.loads((root/'growFour65u7000.json').read_bytes())
    r=json.loads((root/'growFamily65U7000.json').read_bytes())
    assert d['updates']==r['updates']==7000 and d['tasks']==r['tasks']
    assert d['windows']==r['windows']==list(WINDOWS)
    g=r['reports']['growtree']
    assert d['proof']==g['audit'] and d['stop']==g['stop']==224000 and d['cut']==g['cut']==192000
    assert d['columns']==['original','three_copies'] and r['multiplier_twelfths'][0]==3
    data={k:np.asarray(v) for k,v in d['tables'].items()}
    assert all((v>=0).all() for v in data.values())
    x=present(data)
    assert x==d['results']
    info=d['meta']
    assert sum(info['total'])==x['complete']['all']['n']+sum(info['last_edge'])
    assert x['edge']['all']['n']==sum(info['cut_edge'])
    assert sum(info['open'])<=sum(info['last_edge'])
    # Direct four-way forks are a subset of all forks that can give a terminal coefficient of 1/4.
    t=g['terminal']
    n=data['n']
    k=np.add.outer(np.arange(2),np.arange(4))
    for a,b in [(n.sum((2,3)),np.array(g['forks']['n'])[:3]),
                ((n*k).sum((2,3)),np.array(t['n'])[:3,:,0]),
                (data['safety'].sum((2,3,4)),np.array(t['safety'])[:3,:,0]),
                (data['loss'].sum((2,3,4)),np.array(t['loss'])[:3,:,0]),
                ((n*np.maximum(k-1,0)).sum((2,3)),np.array(g['families']['extra'])[:3].sum(2))]:
        assert np.all(a<=b+1.e-6)
    # If both observed paths were successes, two extra failures are possible only for k=2.
    # Exactly one of six observed pairs contains the two successes in that case.
    second=n[:,:,k==2].sum((0,2))/6
    return x,info,g,second


def gain(c,a='any_two',b='all_four'):
    result={k:c[b][k]-v for k,v in c[a].items()}
    assert np.isclose(result['found']+result['duplicate'],result['fail'])
    return result


def main(root):
    x,info,g,second=review(root)
    v=x['complete']['all']
    n=v['n']
    c=v['choices']
    h=c['all_four']
    t=gain(c)
    print('# 四路分裂多发现了多少失败开局？\n')
    print(f"从 58,000 到 65,000 轮，直接一分为四且留足观察时间的开局有 **{n:,} 次**。在这批开局中，保留全部四路比随机保留两路多看到约 **{t['fail']:,.0f} 条失败**。其中 **{t['found']:,.0f} 次**让原先没看到失败的开局暴露出失败，剩下 {t['duplicate']/t['fail']:.1%} 是同次开局中多看到的失败。\n")
    prev=t['duplicate']-second.sum()
    print(f"若严格要求最初的两路中已经有失败，新增失败里符合条件的约 {prev:,.0f} 条（{prev/t['fail']:.2%}）。另有约 {second.sum():,.0f} 条（{second.sum()/t['fail']:.2%}）是原两路全成功、新两路全失败时的第二条。后者等于四路恰好两条失败的开局数除以 6，因为仅一种组合能先取到两条成功。\\n")
    print(f"按原两路中已有失败计算，大齿轮与 RJ45 对应比例分别是 " + '、'.join(f"{(s['duplicate']-second[i])/s['fail']:.1%}" for i in (0,4) for s in [gain(x['complete']['tasks'][i]['choices'])]) + '。\\n')
    print(f"四路里同时有成功和失败的开局数增加约 **{t['mixed']:,.0f} 次**。有 {v['all_failed']:,} 次四路都失败，其中 {v['all_failed_in_8']:,} 次在分裂后 8 步内全部失败，占四路都失败的 {v['all_failed_in_8']/v['all_failed']:.1%}。\n")
    fast=v['all_failed_in_8']
    print(f"这类 8 步内四路全败的开局占四分开局的 {fast/n:.1%}，贡献全部四路失败的 {fast*4/h['fail']:.1%}、同次开局额外失败的 {fast*3/h['duplicate']:.1%}。从结果反查的这类开局，分裂当时未必能识别。\\n")
    print('## 同一批开局，改变统计时保留的路径\n')
    print('| 保留路径 | 失败路径 | 至少一次失败的开局 | 成败都有的开局 | 同次开局额外失败 | 分裂后总步数 |')
    print('|---|---:|---:|---:|---:|---:|')
    for key,label in [('original','原道'),('original_plus_one','原道和一个随机副本'),('any_two','随机两路'),('all_four','全部四路')]:
        a=c[key]
        print(f"| {label} | {a['fail']:,.1f} | {a['found']:,.1f} | {a['mixed']:,.1f} | {a['duplicate']:,.1f} | {a['steps']:,.0f} |")
    print()
    print(f"两路增至四路多用 {t['steps']:,.0f} 个后续仿真步。每多用一万步，看到 {t['fail']*10000/t['steps']:.2f} 条额外失败，发现 {t['found']*10000/t['steps']:.2f} 次此前未见失败的开局，增加 {t['mixed']*10000/t['steps']:.2f} 次成败都有的开局。后两项有重叠。\n")
    print('## 随机两路增至四路，按训练阶段和来源任务拆分\n')
    print('| 范围 | 四路开局数 | 新增失败路径 | 新发现失败开局 | 新增成败都有的开局 | 同次开局额外失败占新增失败 |')
    print('|---|---:|---:|---:|---:|---:|')
    for label,y in [('开熵',x['open']['all']),('关熵边界',x['edge']['all']),('关熵',x['closed']['all']),*zip(LABELS,x['complete']['tasks'],strict=True)]:
        z=gain(y['choices'])
        print(f"| {label} | {y['n']:,} | {z['fail']:,.1f} | {z['found']:,.1f} | {z['mixed']:,.1f} | {z['duplicate']/z['fail']:.1%} |")
    print()
    print('## 解释和复算\n')
    print(f"两卡共有 {sum(info['total']):,} 次直接四路分裂。按实际开局时刻分段，排除训练末尾留不满 350 步的 {sum(info['last_edge']):,} 次。关熵前最后 349 步的开局单列，合计时保留。重复抽中同一初态仍按不同开局计数。只统计直接四分，不含先二分再分。每次四分追踪原道和三个副本，逐道核对重置、终止、失败来源及其间没有再次分配。\n")
    print('随机两路对全部六种组合等权平均，原道加一份对三个副本等权平均，不看结果挑路径。每次开局有 k 条失败时，同次额外失败计 max(k−1, 0)。分裂后步数按被保留路径各自走到终止的步数求和。每路分支系数为 1/4，这里的路径和开局数都未经加权。\n')
    print('这是已走过路径的计数。实际改成两路会影响空出道的使用、抽样和后续策略，这里无法据此判断同预算训练的成功率，也不能把同次开局的多条失败都当成相同的学习信号。\n')
    print('[逐项计数](growFour65u7000.json) · [路径复算](grow_four.py) · [训练权重](GROW_FAMILY_CN.md) · [五库结果](GROW_ENDPOINTS_CN.md)')


if __name__=='__main__':
    main(Path(sys.argv[1]))

"""Summarize exactly one fixed-law pair without changing its pre-registered 11 comparisons."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

from fixed_draw import TAGS,admitted
from fixed_five import verify
from fixed_panel import AGES,label,reference,validate
from fixed_stats import SEED,REPS,SIZES
from grow_progress import same
from sprint_stats import labels,design


def outcome(stats):
    if stats is None:
        return '八点尚未测齐，暂不判断提速。'
    keys=('mean','slope','shift')
    v=[stats['rows'][k]['joint'] for k in keys]
    lo=[None if r is None else r[0]>0 for r in v]
    fast=all(lo) if None not in lo else None
    assert stats['average'] is lo[0] and stats['acceleration'] is fast
    if fast is None:
        return '至少一个汇总项无法计算区间，无法判定是否提速。'
    if fast:
        return '这次单条续训有加速迹象，八点平均、斜率和后半段相对变化的同时区间下端均为正。'
    if lo[0]:
        return '分裂组八点平均领先，未达到预先约定的加速条件。'
    if v[0][1]<0:
        return '分裂组八点平均成功率较低，未达到加速条件。'
    return '八点平均差的同时区间含零，未达到预先约定的加速条件。'


def interval(row):
    if row['joint'] is None:
        return '无有效区间'
    a,b=row['joint']
    return f'[{a:+.4f}, {b:+.4f}]'


def confirm(stats,net):
    assert stats['seed']==SEED and stats['reps']==REPS and tuple(stats['clusters'])==SIZES
    assert len(net)==8 and list(stats['rows'])==labels(8) and stats['family']==11
    pt=design(8)@np.asarray(net)/1024.
    assert stats['defined']==sum(t['joint'] is not None for t in stats['rows'].values())
    for v,x in zip(stats['rows'].values(),pt,strict=True):
        assert abs(v['pp']-x)<1.e-11 and np.isfinite(v['se']) and v['se']>=0
        if v['joint'] is None:
            assert v['se']<=1.e-11
        else:
            assert v['se']>1.e-11 and stats['critical']>0
            np.testing.assert_allclose(v['joint'],x+np.array([-1,1])*v['se']*stats['critical'],atol=1.e-11,rtol=0)
    return outcome(stats)


def row(a,t,pair):
    (left,right)=[t[label(m,a)] for m in TAGS]
    delta={}
    for k,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
        v=pair[k]
        gap=[x-y for x,y in zip(right[col],left[col],strict=True)]
        assert len(gap)==5 and gap==v['by_task']
        assert sum(gap)==v['net']==sum(v['by_bank'])==v['increases']-v['decreases']
        delta[k]=sum(gap)
    assert sum(delta.values())==0 and right['success']-left['success']==delta['clean']
    return (left['success'],right['success'],delta,pair['clean']['by_task'])


def render(title,points,stats):
    nums=list(points)
    assert nums==list(range(73,nums[-1]+1))
    end=nums[-1]
    net=[v[2]['clean'] for v in points.values()]
    verdict=confirm(stats,net) if stats is not None else outcome(None)
    lines=[f'# 固定{title}开局表后，分裂能否加快学习','',f'**{verdict}**','',
           '两组从同一个 72,000 轮模型出发，固定开局分布，每千轮各用 262,144,000 个仿真步，含副本。方案规定第 76,000 轮后从各自的模型与优化器状态继续。全程保留 0.006 熵系数和原始二值奖励。两组都每两千轮重拟合开局风险，拟合结果不改变抽样。','',
           '分裂组每隔 8 个仿真步统一检查，已走 8–128 步的局参与排序。每卡每次至多 40 份，最多用一半刚重置的道，不足时少分。每局最多一次二分，两路各带半权走到自然终止。对照同样给候选打分，复制数为零。','',
           '## 同轮成功率','',
           '每点用相同五库、五任务各 20,480 局。时限 15 秒，动作限幅 0.9，各模型用训练得到的动作标准差。差值都按分裂减不分裂计算，失败列为正表示失败增加。','',
           '| 千轮 | 不分裂 | 分裂 | 不分裂成功局 | 分裂成功局 | 多成功 | 安全失败变化 | 纯超时变化 |',
           '|---:|---:|---:|---:|---:|---:|---:|---:|']
    if stats is not None:
        lines[4:4]=['![两组逐点成功率、同轮差值与 11 项同时区间](fixedCurve80.png)','']
    for a,(u,v,d,_) in points.items():
        lines.append(f"| [{a}](fixedPoint{a}.json) | {u/1024:.3f}% | {v/1024:.3f}% | {u:,} | {v:,} | {d['clean']:+d} | {d['safety']:+d} | {d['timeout']:+d} |")
    if stats is not None:
        lines+=['','## 预先约定的 11 项同时区间','',
                '| 分裂减不分裂 | 差值 | 同时 95% 区间 |','|---|---:|---:|']
        names={'mean':'八点平均','slope':'每千轮斜率','shift':'后四点的差减前四点的差'}
        for k in (*names,*map(str,nums)):
            v=stats['rows'][k]
            lines.append(f"| {names.get(k,k+' 千轮')} | {v['pp']:+.4f} | {interval(v)} |")
        lines+=['','差值以百分点计，斜率按每千轮的百分点计。八点拟合含截距，不计共同起点。平均差、斜率差、后半段相对前半段的变化三项同时区间下端全大于零，才称这次有加速迹象。','',
                '任务内合并五库，用库号和槽号区分 37,530 个初态槽。同槽的局、各轮和两组共同重抽。每次以各任务实际抽中局数作分母，再对五任务等权平均。重抽 5,000 次，以 11 项标准化偏差绝对值的最大值给出同时区间。']
    lines+=['','## 各任务多成功的局数','',
            '| 千轮 | 大齿轮 | 16 mm | 12 mm | 8 mm | RJ45 |','|---:|---:|---:|---:|---:|---:|']
    for a,(_,_,_,v) in points.items():
        lines.append('| '+str(a)+' | '+' | '.join(f'{x:+d}' for x in v)+' |')
    lines+=['','两组各训练一次。评测库曾用于多次比较，区间只反映这批初态的不确定性，不含复训波动。这里比较的是同一固定表下是否分裂，和动态重采样主线的差异还包含换表及停止刷新抽样概率的影响。','',
            '[方案](FIXED_SPLIT_CN.md) · [选表依据](FIXED_DECISION_CN.md) · [逐局核验](fixed_panel.py) · [配对重抽](fixed_stats.py)'+(' · [八点汇总](fixedFull80.json)' if stats is not None else '')]
    return '\n'.join(lines)


def read(folder,end,full):
    assert end in AGES and (not full or end==80)
    f=folder/'fixedGate80.json'
    cfg=json.loads(f.read_bytes())
    admitted(cfg)
    h=sha256(f.read_bytes()).hexdigest()
    title={'slot':'逐槽','ten':'十档'}[cfg['selected']]
    rows={}
    summary=None
    parents={}
    if full:
        combined=json.loads((folder/'fixedFull80.json').read_bytes())
        verify(combined)
        assert tuple(combined['ages'])==AGES and combined['settings']==cfg and combined['gate']==h
        assert combined['files'][f.name]==h
        validate(combined['training'],AGES,cfg,h,combined['parents'])
        summary=combined['stats']
    for a in range(73,end+1):
        p=folder/reference(a)
        d=json.loads(p.read_bytes())
        names=[label(m,a) for m in TAGS]
        verify(d)
        assert d['ages']==[a] and d['order']==names and d['settings']==cfg
        assert d['gate']==d['files'][f.name]==h and d['parents']==parents
        validate(d['training'],(a,),cfg,h,parents)
        assert set(d['pairs'])=={str(a)}
        rows[a]=row(a,d['totals'],d['pairs'][str(a)])
        if full:
            same(combined,d,names)
            assert combined['files'][p.name]==sha256(p.read_bytes()).hexdigest()
            assert d['pairs'][str(a)]==combined['pairs'][str(a)]
        if a==76:
            parents={m:d['totals'][label(m,a)]['sha'] for m in TAGS}
    return render(title,rows,summary)


if __name__=='__main__':
    assert sys.argv[3] in ('points','full')
    print(read(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]=='full'))

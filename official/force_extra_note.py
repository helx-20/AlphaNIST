"""Verify and render the two predeclared follow-ups using aggregated paired outcomes only."""
import json
from pathlib import Path
import sys

import numpy as np
from force_note import ENDS,TASKS,read

LABELS={'success':'成功率增加','force_removed':'超力减少','two_five_removed':'第 2–5 步超力减少'}


def check(row,arms,links,n):
    assert tuple(row['order'])==ENDS
    overall={}
    for m in arms:
        a=np.array(row['counts'][m])
        assert a.shape==(6,5) and a.min()>=0 and np.all(a.sum(0)==n//5)
        overall[m]=a
        if 'by_bank' in row:
            b=np.array(row['by_bank'][m])
            assert b.shape==(n//20480,6) and b.min()>=0 and np.all(b.sum(1)==20480)
            np.testing.assert_array_equal(a.sum(1),b.sum(0))
    for u,v in links:
        t=np.array(row['transfers'][u+'_to_'+v])
        assert t.shape==(5,6,6) and t.min()>=0
        np.testing.assert_array_equal(t.sum(2).T,overall[u])
        np.testing.assert_array_equal(t.sum(1).T,overall[v])
    return overall


def increments(old,new):
    x=(new-old).sum(1)
    assert x.shape==(6,) and abs(x.sum())<1.e-8
    return dict(success=x[0],two_five_removed=-x[2],force_removed=-x[1:4].sum())


def verify(d,mat,links,n,extra,seed):
    names=tuple(LABELS) if extra else ('success','force_removed')
    assert (d['seed'],d['draws'],d['family'])==(seed,5000,len(names)*len(links))
    signs={}
    for u,v in links:
        delta=increments(mat[u],mat[v])
        for k in names:
            it=d['items'][v+'_'+u+'_'+k]
            assert abs(it['pp']-100*delta[k]/n)<1.e-10
            if it['joint'] is None:
                assert it['direction']=='undefined' and it['se']<=1.e-11
            else:
                lo,hi=it['joint']
                assert lo<it['pp']<hi and it['se']>0
                np.testing.assert_allclose([lo,hi],it['pp']+np.array([-1,1])*d['critical']*it['se'])
                assert it['direction']==('positive' if lo>0 else 'negative' if hi<0 else 'unresolved')
        signs[u]=all(d['items'][v+'_'+u+'_'+q]['direction']=='positive' for q in names)
    if extra:
        assert d['all_positive']==signs
    return signs


def outcomes(mat,arms):
    print('| 组别 | 成功率 | 成功 | 首步超力 | 2–5 步超力 | 其后超力 | 其他安全失败 | 纯超时 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    for m in arms:
        c=mat[m].sum(1)
        print(f'| {m} | {100*c[0]/c.sum():.4f}% | '+' | '.join(f'{v:,}' for v in c)+' |')
    print()


def comparisons(d,links):
    print('| 比较 | 指标 | 变化（百分点） | 同时 95% 区间 |')
    print('|---|---|---:|---:|')
    for u,v in links:
        for k,label in LABELS.items():
            key=v+'_'+u+'_'+k
            if key not in d['items']:
                continue
            it=d['items'][key]
            s='无法估计' if it['joint'] is None else '[{:+.4f}, {:+.4f}]'.format(*it['joint'])
            print(f"| {v} − {u} | {label} | {it['pp']:+.4f} | {s} |")
    print()


def task_table(data,links):
    print('各列均为实验组减去对照组的局数变化。正数表示这类结局变多。\n')
    print('| 实验组 − 对照 | 任务 | 成功 | 首步超力 | 2–5 步超力 | 其后超力 | 其他安全失败 | 纯超时 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for u,v in links:
        for i,task in enumerate((*TASKS,'合计')):
            diff=data[v]-data[u]
            z=diff[:,i] if i<5 else diff.sum(1)
            assert z.sum()==0
            print(f'| {v} − {u} | {task} | '+' | '.join(f'{q:+,}' for q in z)+' |')
    print()


def transition(rows,links):
    for u,v in links:
        t=np.array(rows['transfers'][u+'_to_'+v]).sum(0)
        contact=t[1:4]
        out=contact[:,0].sum()
        lost=t[0,1:4].sum()
        other=contact[:,4:].sum()
        back=t[4:,1:4].sum()
        net=t[1:4].sum()-t[:,1:4].sum()
        assert net==out-lost+other-back
        print(f'{u} 换成 {v}，超力转成功 {out} 局，成功转超力 {lost} 局。'
              f'超力转其他失败 {other} 局，其他失败转超力 {back} 局。合计超力降幅为 {net:+d} 局。\n')


def scaled(root):
    d=json.loads((root/'forceScaleCheck105.json').read_bytes())
    for name,h in d['files'].items():
        read(root/name,h)
    links=(('M','C'),('MR','CR'))
    arms=('M','C','MR','CR')
    assert (d['at'],d['trials'],d['slots'],d['scale'])==(92000,102400,37530,.6)
    table=check(d['reasons'],arms,links,102400)
    for m,key in zip(d['codes'],d['order'],strict=True):
        np.testing.assert_array_equal(table[m][0],d['totals'][key]['by_task'])
    both=verify(d['secondary'],table,links,102400,False,105092)
    print('# 超力分型与六成推理噪声\n')
    print('按[事先约定](FORCE_SCALE_CN.md)，第 92 千轮的四组策略都将推理动作标准差乘 0.6。'
          'M 按成败分配额外训练初态，C 将超力失败的分数乘三。带 R 表示训练时还可从上次安全失败前八步重新开始。'
          '五库评测都从头走，每组 102,400 局。\n')
    for u,v in links:
        x=increments(table[u],table[v])
        s='两项改善的区间下端均为正' if both[u] else '未同时证实两项改善'
        print(f"- {v} 相对 {u} 的成功局数变化 {x['success']:+d}，超力局数变化 {-x['force_removed']:+d}。{s}。")
    print()
    outcomes(table,arms)
    comparisons(d['secondary'],links)
    transition(d['reasons'],links)
    print('## 各任务的结局变化\n')
    task_table(table,links)
    print('四项区间共同校正，逐库逐任务按初态配对重抽 5,000 次。'
          '这一点只看推理噪声缩小后能否保留差异。训练只跑过一次，区间不含重新训练的波动。'
          '详见[逐类转移和统计](forceScaleCheck105.json)及[原噪声八点比较](FORCE_RESULT_CN.md)。')


def touch(root):
    data=json.loads((root/'touchFull105.json').read_bytes())
    arms=('MR','CR','B')
    links=(('MR','B'),('CR','B'))
    by_age={}
    for a in range(85,89):
        name=f'touchPoint{a}.json'
        d=read(root/name,data['inputs'][name])
        ref=read(root/f'forcePoint{a}.json',d['reference'][f'forcePoint{a}.json'])
        assert ref['at']==d['at']==1000*a
        summary=check(d,arms,links,d['trials'])
        assert d['banks']==data['primary' if a==88 else 'secondary']['banks']
        if a==88:
            first=summary
            for m in arms[:-1]:
                np.testing.assert_array_equal(first[m],ref['reasons']['counts'][m])
        lower={}
        for m in arms:
            sub=np.array(d['by_bank'][m])[[d['banks'].index(k) for k in (2454100,2454300)]].sum(0)
            lower[m]=sub[:,None]
            assert sub.sum()==40960
        by_age[a]=lower
    secondary={m:np.mean([s[m] for s in by_age.values()],0) for m in arms}
    assert data['primary']['clusters']==37530
    state=verify(data['primary'],first,links,102400,True,1052588)
    verify(data['secondary'],secondary,links,40960,True,1052524)
    print('# 单独提高第 2–5 步超力权重的结果\n')
    print('三组从同一策略训练 4,000 轮，都允许从安全失败前八步重开。'
          'MR 按成败加份，CR 对所有超力乘三，B 只对第 2–5 步超力乘三。'
          '改动只用于分配训练初态，五库均从头评测，保留原推理噪声。\n')
    for u,v in links:
        s='三项区间下端都为正' if state[u] else '三项没有全部通过'
        change=increments(first[u],first[v])
        print(f"- B 相对 {u}，成功局数变化 {change['success']:+d}，第 2–5 步超力变化 {-change['two_five_removed']:+d}，"
              f"全部超力变化 {-change['force_removed']:+d}。按[约定](TOUCH_DATA_CN.md)，{s}。")
    print('\n## 第 88 千轮五库主比较\n')
    outcomes(first,arms)
    comparisons(data['primary'],links)
    transition(d,links)
    task_table(first,links)
    print('## 两库四点均值\n')
    print('固定两个库，每组每点 40,960 局。下表列失败总数，随后给出第 85–88 千轮等权均值的差。\n')
    print('| 千轮 | MR | CR | B |\n|---|---:|---:|---:|')
    for a,row in by_age.items():
        print(f'| {a} | '+' | '.join(str(int(row[m][1:].sum())) for m in arms)+' |')
    print()
    comparisons(data['secondary'],links)
    print('两张区间表中正数表示改善。每表六项共同校正，逐库逐任务以同一初态为单位配对重抽 5,000 次。'
          '两库与五库末点有重合，也只做了一次训练，不能据此判断跨种子表现。'
          '详见[两张统计表](touchFull105.json)与[五库转移数](touchPoint88.json)。')


if __name__=='__main__':
    {'touch':touch,'scaled':scaled}[sys.argv[2]](Path(sys.argv[1]))

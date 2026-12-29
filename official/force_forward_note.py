"""Report standardized future rates with conditional time-band comparisons."""
from pathlib import Path
import json,sys
import hashlib
import numpy as np

SHA='6ce0e217814d58aa5c35442c24ba45fdf7d59843a8be20e409101992363e5c15'
TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')


def stats(rows):
    same,indep,weight=0.,0.,0.
    per=[]
    for j,r in enumerate(rows):
        z=r['cross']
        h=np.asarray(z['table'])
        assert j==r['task'] and h.shape==(3,3) and np.all(h>=0) and h.sum()>0
        p=h/h.sum()
        a,b=p.sum(1),p.sum(0)
        actual=np.trace(p)
        null=a@b
        np.testing.assert_allclose([h.sum(),actual,null],[z['mass'],z['same'],z['independent']])
        np.testing.assert_allclose(np.stack([np.diag(p)/a,b],axis=1),z['by_row'])
        same+=h.sum()*actual
        indep+=h.sum()*null
        weight+=h.sum()
        per.append((actual,null,z['by_row']))
    return weight,100*same/weight,100*indep/weight,per


def total(rows,key):
    assert abs(sum(t['mass'] for t in rows)-1)<1.e-10
    return np.sum([r[key] for r in rows],axis=0)


def note(root):
    raw=(root/'forceForward105.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA
    d=json.loads(raw)
    windows=d['windows']
    assert list(windows)==['88','92','96','100']
    old=d['tables']
    assert old['M']['moved']==0 and old['C']['moved']==40140
    print('# 同一个训练起点再次超力，会发生在同一阶段吗？')
    print()
    print('**有明显的阶段重复性。** 取 76–84 千轮历史和后续原库训练各一次，在两次都超力的条件下，同阶段的比例约 77%–80%。如果只保留各任务两期的早晚构成，让两期阶段互相独立，则约为 38%–39%。这里按原成败混合表 M 的起始抽样概率折算。')
    print()
    print('这说明区分失败发生的阶段能提供信息。哪一类更容易通过多练得到改善，仍需看[改表后的训练](FORCE_DATA_CN.md)。本分析只读原库训练日志。没有把评测起点或结局用于分配训练数据。')
    print()
    print('## 同一初态在两段都超力时，按任务比较')
    print()
    print('三个阶段沿用首步、第 2–5 步、从第 6 步起。各任务分别计算两期的 3×3 表，再按两期都超力的概率加权。下表的三个口径分别是原库 P、成败混合表 M、超力三倍表 C。每格按“实际同段 / 阶段独立”列百分比。')
    print()
    print('| 后续训练段（千轮） | 每槽至少完成 | P | M | C |')
    print('|---|---:|---:|---:|---:|')
    for k,r in windows.items():
        s=[stats(r['laws'][x]) for x in ('P','M','C')]
        print(f"| {int(k)-4}–{k} | {r['minimum']} | "+' | '.join(f'{a:.2f} / {b:.2f}' for _,a,b,_ in s)+' |')
    print()
    print('按 M 的起始抽样概率，以下每格为同段率减独立参照，单位为百分点。')
    print()
    print('| 任务 | 84–88 | 88–92 | 92–96 | 96–100 |')
    print('|---|---:|---:|---:|---:|')
    for j,t in enumerate(TASKS):
        rows=[stats(r['laws']['M'])[3][j] for r in windows.values()]
        print('| '+t+' | '+' | '.join(f'{100*(a-b):+.2f}' for a,b,_ in rows)+' |')
    print()
    print('## 用原库后续实测频率衡量改表挑中了哪些初态')
    print()
    print('保持 84 千轮的风险预测和同一段原库后续记录不动，只换抽初态的概率。下表均为每万次抽样折算的次数。最后两列要求在同一初态的两个不同试次中，第一局超力、第二局成功。该量区分了反复超力和两种结局均可能出现的起点。')
    print()
    print('| 后续训练段（千轮） | M 超力 | C 超力 | 增量 | M 超力后另一次成功 | C 超力后另一次成功 |')
    print('|---|---:|---:|---:|---:|---:|')
    for k,r in windows.items():
        a,b,c,e=[total(r['laws'][x],key)[:3].sum()*10000 for key in ('frequencies','mixed') for x in ('M','C')]
        print(f'| {int(k)-4}–{k} | {a:.2f} | {b:.2f} | {b-a:+.2f} | {c:.2f} | {e:.2f} |')
    print()
    print('只给某一阶段的超力三倍加份分数时，以下是相对 M 的每万次抽样差值。四段等权。每行独立分配后再取整，不能把三行相加当作 C。')
    print()
    print('| 提高哪类的分数 | 更换的额外份数 | 首步超力 | 2–5 步超力 | 较晚超力 | 其他安全失败 | 纯超时 | 总超力 | 总失败 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for key,name in zip(('first','two_five','later','C'),('首步','第 2–5 步','第 6 步起','三类一起')):
        diff=np.mean([total(r['laws'][key],'frequencies')-total(r['laws']['M'],'frequencies')
                      for r in windows.values()],axis=0)*10000
        print(f"| {name} | {old[key]['moved']:,} | "+' | '.join(f'{x:+.2f}' for x in (*diff,diff[:3].sum(),diff.sum()))+' |')
    print()
    print('## 如何复算')
    print()
    print('1. 每个窗口只读原库训练。先合并两卡同一初态的完成数和失败数。历史 35,728,420 局，后续四段每槽都有至少两次完成。每槽用该段实测频率，避免反复抽到的初态重复计权。')
    print('2. 每个初态的抽样概率 q 由该表的份数和冻结的起始风险计算，一半按份数，一半按份数乘风险归一。任务内令两期各阶段的超力频率为 u、v，累加 q×u×v 的外积。用总和归一后，对角和为同阶段率，行列边际内积为独立参照。')
    print('3. 每槽 n 局中超力 c 次、成功 s 次。用 c/n 和 cs/[n(n−1)] 分别估计超力率和有序两次抽取一超力一成功的比例，再按 q 折算。两次来自同段内的不同试次，无先后时间要求。')
    print('4. 训练策略随轮次变化，后续四段沿用一个训练历程，历史也用于构表。这里描述的是这条线的重复性和抽样侧重，无法据此推断因果、独立复现实验的误差或新策略的实际失败率。')
    print()
    print('见[按任务原表](forceForward105.json)、[逐槽计算](force_forward.py)和[合成检查](test_force_forward.py)。')


if __name__=='__main__':
    note(Path(sys.argv[1]))

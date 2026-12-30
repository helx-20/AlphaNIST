"""Read the registered first-command test; average paired transition counts with two controls."""
from pathlib import Path
import json,sys
import numpy as np

NAMES=('成功','首步超力','越界','关节超速','纯超时','后续超力')
TASKS=('大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45')
LABEL=['全库','剔除原 20 个起点','初始位置和倾角达标','其余起点']
GROUP=['all','unseen','aligned','unaligned']


def number(x):
    return f'{int(x):,}' if int(x)==x else f'{x:,.1f}'


def mark(d):
    q=d['interval']
    return '恒定' if q is None else f'[{q[0]:+.4f}, {q[1]:+.4f}]'


def paired(v):
    x=np.array(v['counts'])
    both=(np.array(v['cross']['01'])+np.array(v['cross']['21']))/2
    np.testing.assert_equal(both.sum(1),(x[0]+x[2])/2)
    np.testing.assert_equal(both.sum(0),x[1])
    ch=both.sum(0)-both.sum(1)
    assert ch[0]==v['delta'] and ch[0]==v['gained']-v['lost'] and ch.sum()==0
    assert both[1:,0].sum()==v['gained'] and both[0,1:].sum()==v['lost']
    return both,ch


def make(root):
    a=json.loads((root/'ease120formal.json').read_bytes())
    p=a['panels']
    z=a['inference']
    y=z['tests']
    assert a['proof']['phase']=='formal' and z['levels']==25 and z['seed']==120667 and len(y)==8
    full=p['all']
    assert full['n']==102400 and p['seen']['slots']==20 and full['slots']==37530
    for v in p.values():
        paired(v)
    x=np.array(full['counts'])
    net=y['half_all']
    unseen=y['half_unseen']
    keep,chg=paired(full)
    baseline=(x[0]+x[2])/2
    print(f"""# 首步动作减半，五库整体会怎样

十万轮动态重开组，六成动作噪声。把每一次开局的七个臂关节第一步指令在限幅后减半，夹爪保持原样。第二步起，策略根据各自观测决定动作。所有组保留原初态、仿真道、终止条件和每步随机数。

五库 102,400 次里，两次原样执行分别成功 {x[0,0]:,}、{x[2,0]:,} 次。首步减半成功 {x[1,0]:,} 次，相对两次原样的均值，净变化 {chg[0]:+,g} 次，成功率差 {net['delta']:+.4f} 个百分点，95% 同时区间 {mark(net)}。剔除先前挑出过首步超力的 20 个初态，成功率差 {unseen['delta']:+.4f}，区间 {mark(unseen)}。

## 首步过关以后

下表只统计最终结局。原样均值等于两次原样计数的平均，允许半次。超力优先于越界和超速，同步触发成功仍按安全失败判。

| 最终结局 | 原样一 | 原样二 | 原样均值 | 首步减半 | 减半后变化 |
|---|---:|---:|---:|---:|---:|""")
    for j in (0,1,5,2,3,4):
        print(f'| {NAMES[j]} | {x[0,j]:,} | {x[2,j]:,} | {number(baseline[j])} | {x[1,j]:,} | {chg[j]:+,g} |')
    print(f"""
原先首步超力、减半后最终装好的有 {number(keep[1,0])} 次，另有 {number(keep[1,5])} 次随后仍超力。反过来，原先装好、减半后首步超力的有 {number(keep[0,1])} 次，随后超力的有 {number(keep[0,5])} 次。全部结局合并，平均挽回 {number(full['gained'])} 次，丢失 {number(full['lost'])} 次。

## 原来挑出的起点以外

按原评测记录中的初态判定几何条件。横向偏差小于 2.5 毫米、高度小于 1 毫米、倾角和小于 0.025 弧度，三项同时满足才算达标。没有用出动作后的力或结果分组。

| 范围 | 试次数 | 初态数 | 减半净增 | 减半差及区间 | 原样二减一及区间 |
|---|---:|---:|---:|---|---|""")
    for k,n in zip(GROUP,LABEL,strict=True):
        v=p[k]
        h,r=y['half_'+k],y['repeat_'+k]
        print(f"| {n} | {v['n']:,} | {v['slots']:,} | {v['delta']:+g} | {h['delta']:+.4f} {mark(h)} | {r['delta']:+.4f} {mark(r)} |")
    print(f"""
成功率差按百分点计。按五库和五任务分层，整组抽取相同初态的所有试次，5,000 次配对重抽，八项同时临界倍数 {z['critical']:.5f}。分组使用各自试次数作分母。这里度量初态抽样误差，不含训练种子的变化。旧评测里的 396 次失败只用于事先确定检查范围，本次使用新动作噪声序列，基线随之改变。

## 五个任务的代价和收益

下表列同局平均挽回与丢失。几何两档与新旧两档分别划分全库。正的失败变化表示对应失败增加。

| 分组 | 试次 | 挽回 | 丢失 | 净成功 | 首步超力变化 | 后续超力变化 | 其余失败变化 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for k,t in [('all','全库'),('seen','先前 20 个起点'),*zip(GROUP[1:],LABEL[1:]),*((f't{i}',n) for i,n in enumerate(TASKS))]:
        v=p[k]
        _,ch=paired(v)
        print(f"| {t} | {v['n']:,} | {number(v['gained'])} | {number(v['lost'])} | {ch[0]:+g} | {ch[1]:+g} | {ch[5]:+g} | {ch[2:5].sum():+g} |")
    print("""
## 逐局结局如何改变

每行是原样的结局，每列是首步减半后的结局。每次分别和两次原样配对，表内取平均。

| 原样结局 | 成功 | 首步超力 | 越界 | 关节超速 | 纯超时 | 后续超力 |
|---|---:|---:|---:|---:|---:|---:|""")
    for n,row in zip(NAMES,keep,strict=True):
        print('| '+n+' | '+' | '.join(number(i) for i in row)+' |')
    print("""
该对照只改变评测副本上的首步指令，用来检查模型对首动的敏感性。没有改变训练设置或正式成绩，也没有检验实物。不能把首步减半的结果当成重采样已经达到的水平。

可复算材料包括 EASE_PLAN_CN.md、ease_replay.py、ease_check.py、ease120formal.json 和 ease_note.py。试验未合并流程短测。""")


if __name__=='__main__':
    make(Path(sys.argv[1]))

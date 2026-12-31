"""Summarize control-rate and internal solver observations, never rescoring the stored policies."""
from pathlib import Path
import json,sys

TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米圆杆','RJ45']


def rate(a,n):
    return f'{a:,}（{100*a/n:.2f}%）' if n else '无记录'


def note(d):
    proof=d['proof']
    assert proof['phase']=='formal' and len(proof['rows'])==40
    meter=proof['meter']
    q=d['panels']
    for key in q:
        g=q[key]
        assert sum(g[x]['n'] for x in ('success','force','other'))==g['all']['n']
        for label,h in g.items():
            assert h['n']==sum(h['mask'])==sum(h['before'])
            assert h['phases'][-1]==sum(h['mask'][1::2])
            assert h['ticks']==h['peak'][0]==h['run'][0]==h['next'][0]
            assert h['once']+h['run'][1]<=h['ticks']
            assert h['next'][1]==sum(h['before'][1::2])
            if label!='all' and label!='force':
                assert h['ticks']==h['internal']
            if key=='-1':
                for k in ('n','frames','ticks','internal','once'):
                    assert h[k]==sum(t[label][k] for name,t in q.items() if name!='-1')
    a=q['-1']['all']
    s=q['-1']['success']
    f=q['-1']['force']
    assert a['n']==102400 and a['phases'][-1]==f['n']
    assert s['phases'][-1]==0 and a['frames']==sum(t['n'] for t in proof['rows'])
    e=f['before']
    print(f"""# 两次动作判定之间，装配力发生了什么

十万轮动态重开模型，六成噪声，五库 102,400 局。依照原判定成功的 {s['n']:,} 局中，{rate(s['ticks'],s['n'])} 在动作内至少一次读到超过 50 牛。其中连续两个以上求解子步越线的有 {s['run'][1]:,} 局。

按原规则判超力的 {f['n']:,} 局中，{rate(e[1]+e[3],f['n'])} 在最终动作之前就曾有子步超过 50 牛。只看此前动作末尾读数从未超过 5 牛的 {e[0]+e[1]:,} 局，{e[1]:,} 局已有这种峰值，另 {e[0]:,} 局直到最终动作才首次过线。

## 成功局的峰值

原判定每 40 毫秒读一次工件与底座之间的合力大小。这里把每个动作拆开观察，读 32 个求解子步，每次相隔 1.25 毫秒。一次小于两个子步间隔的尖峰也可能被一次采样命中。表中按局计数，超过更高阈值的局也计入更低阈值列。

| 任务 | 成功 | 超过 50 牛 | 超过 70 牛 | 超过 100 牛 | 仅一个子步超过 50 牛 | 连续至少两个 | 连续至少八个 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for i,name in [*enumerate(TASKS),(-1,'合计')]:
        v=q[str(i)]['success']
        print(f"| {name} | {v['n']:,} | {rate(v['peak'][0],v['n'])} | {v['peak'][1]:,} | {v['peak'][2]:,} | {v['once']:,} | {v['run'][1]:,} | {v['run'][3]:,} |")
    print(f"""
另有 {s['ticks']-s['once']-s['run'][1]:,} 局多次越线但每次都只占一个子步。连续计数在同一局内跨动作累积，遇到终止就清空。连续两次读数只能说明相隔 1.25 毫秒的两次采样都高，不能直接换算成受力持续时间。

## 失败前能看到多少预警

只看最终判超力的局。下表的“先前”只取最终动作之前的完整动作，第一步就超力的局落在没有任何先前读数的第一列。各行后四列互斥并加回总数。

| 任务 | 判超力 | 先前末值都 ≤5 牛，子步未过 50 牛 | 末值都 ≤5 牛，子步过 50 牛 | 有末值 >5 牛，子步未过 50 牛 | 有末值 >5 牛，子步过 50 牛 |
|---|---:|---:|---:|---:|---:|""")
    for i,name in [*enumerate(TASKS),(-1,'合计')]:
        v=q[str(i)]['force']
        print(f"| {name} | {v['n']} | "+' | '.join(map(str,v['before']))+' |')
    print(f"""
相对原超力时刻，提前至少 1、2、4、8 个动作就出现过峰值的依次有 {f['next'][1]}、{f['next'][2]}、{f['next'][3]}、{f['next'][4]} 局。这些读数目前没有送给策略。判断它们有没有预测能力，还要看同样的峰值在成功局里出现多少次。

## 每个动作只读一次时，读数时点的影响

沿同一条轨迹，分别只看每个动作内第 8、16、24、32 次读数。每列是至少一次超过 50 牛的局数。不同列可能重叠，第四列对应原末次判定。换时点真要提前终止，后面的轨迹也会改变，表中不推演这种成绩。

| 按原判据分类 | 局数 | 10 毫秒 | 20 毫秒 | 30 毫秒 | 40 毫秒 | 前 31 个子步中至少一次 |
|---|---:|---:|---:|---:|---:|---:|""")
    for k,name in [('success','成功'),('force','超力'),('other','其他失败'),('all','合计')]:
        v=q['-1'][k]
        print(f"| {name} | {v['n']:,} | "+' | '.join(f'{x:,}' for x in v['phases'][7::8])+f" | {v['internal']:,} |")
    print(f"""
## 核对范围

{a['frames']:,} 个首局有效动作，共 {32*a['frames']:,} 次读数。每个动作的末次读数和原传感器比较，过线判定不一致 0 次，最大数值差 {a['maxdelta']:.6g} 牛。每个物理步八个求解子步。后端的碰撞检测间隔参数为 {meter['every']}。这些时间点不能当作独立碰撞试验。

沿用此前两遍五库评测的初态和高斯噪声。逐项核对首指令后，对应两遍有 {sum(x['command'][0][0] for x in proof['rows']):,} 和 {sum(x['command'][1][0] for x in proof['rows']):,} 次存在数值差异。增设读数可能改变仿真时序，以上数据来自本次独立重跑，不能用来追认原来哪一局出现了峰值。

读到的力来自接触求解器，短峰也可能受时间步长、接触计算和几何误差影响。是否会造成实物损伤需要独立测量。本次没有改变任何模型输入、训练、超力阈值或原五库成绩。
""".rstrip())


if __name__=='__main__':
    note(json.loads((Path(sys.argv[1])/'phase120formal.json').read_bytes()))

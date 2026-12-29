"""Explain which changes precede extra exposure during fresh online starts."""
from pathlib import Path
import os,sys
import numpy as np
from fresh_age_note import load,PAIRS,TASKS,CODES
from fresh_carry import explain,origin,combined


def compute(home,k,j):
    h={n:load(home,k,n,j)[0] for n in CODES}
    out={}
    for a,b in PAIRS:
        x,y=h[a],h[b]
        parts,carry=explain(x,y)
        table=combined(parts)
        adj=np.stack([origin(i,l,f) for i,l,f in zip(x,y,parts,strict=True)])
        detail=parts[:,32:,1,:].sum(1)
        early=adj[:,:32,0].sum(1)
        late=adj[:,32:,0].sum(1)
        np.testing.assert_allclose(early+late,detail[:,3],atol=1e-11)
        out[a+'−'+b]=dict(rows=table,detail=detail,early=early,late=late,
                          steps=carry[:,32:].sum((0,1)),onset=adj)
    return out


def fmt(v):
    return ' | '.join(f'{x:+.6f}' if abs(x)>5e-7 else '0.000000' for x in v)


def render(home,k):
    assert k in (92,96,100)
    windows=range(88,k+1,4)
    d={a:compute(home,a,1) for a in windows}
    print('# 训练中，为什么走到后面的动作更多？')
    print()
    z=d[k]['MR−M']
    v=z['rows']['late']
    print(f"第 {k-4}–{k} 千轮，在加一倍训练初态的基础上允许重开，折回原库后，从头开局的晚期安全失败率变化为 **{v.sum():+.4f} 个百分点**。当步风险项 {v[0]:+.4f}，在场量项 {v[1:].sum():+.4f}。后者中 {v[3]:+.4f} 来自此前成功结束比例的变化，{v[2]:+.4f} 来自此前安全失败比例的变化。")
    print()
    print(f"与[逐步核对](FRESH_AGE_{k}_CN.md)相同，P 用原库，M 使训练库份数翻倍，MR 还可从安全失败前八步重开。这里的晚期指第 33 步及以后。只看从头开局的训练轨迹，按任务分别计算后合计。统计量以失败率百分点为单位，正数对应失败增加。")
    print()
    print('## 晚期安全失败')
    print()
    print('每一行的净差等于后四项之和。起始权重项保留抽样带来的两组总质量差。纯超时只在第 350 步发生，不会改变后面的在场量。')
    print()
    print('| 截止千轮 | 比较 | 净差 | 当步安全风险 | 起始权重 | 此前安全失败 | 此前成功结束 |')
    print('|---:|---|---:|---:|---:|---:|---:|')
    for a,arms in d.items():
        for key,g in arms.items():
            v=g['rows']['late']
            print(f"| {a} | {key} | {fmt([v.sum(),*v[:4]])} |")
    print()
    print('## 此前成功结束的影响从什么时候开始？')
    print()
    print('按当步成功比例发生差异的时刻归账。每一段的数字包括它对更晚的所有安全失败的在场量影响，最后一列加回上表的此前成功结束项。')
    print()
    print('| 截止千轮 | 比较 | 1–32 | 33–64 | 65–128 | 129–256 | 257–350 | 合计 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|')
    for a,arms in d.items():
        for key,g in arms.items():
            v=g['onset'][:,:,0].sum(0)
            line=[v[b:e].sum() for b,e in ((0,32),(32,64),(64,128),(128,256),(256,350))]
            assert abs(sum(line)-g['rows']['late'][3])<1e-11
            print(f'| {a} | {key} | {fmt([*line,sum(line)])} |')
    print()
    print('## 各任务对总体差异的贡献')
    print()
    print('下表只比较是否允许重开。最后两列加回此前成功结束项。')
    print()
    print('| 截止千轮 | 任务 | MR−M | 当步安全风险 | 在场量合计 | 起始权重 | 此前安全失败 | 1–32 成功 | 33 步起成功 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    for a,arms in d.items():
        g=arms['MR−M']
        for j,name in enumerate(TASKS):
            v=g['detail'][j]
            print(f"| {a} | {name} | "+fmt([v.sum(),v[0],v[1:].sum(),v[1],v[2],g['early'][j],g['late'][j]])+' |')
    print()
    print('## 与整局结果核对')
    print()
    print('从头开局的每一次失败恰好落在前三类之一。纯超时和安全失败均按失败处理，没有另给更快完成加分。')
    print()
    print('| 截止千轮 | 比较 | 1–32 步安全 | 晚期安全 | 纯超时 | 失败净差 |')
    print('|---:|---|---:|---:|---:|---:|')
    for a,arms in d.items():
        for key,g in arms.items():
            print(f'| {a} | {key} | '+fmt([v.sum() for v in g['rows'].values()])+' |')
    print()
    print('## 算法与解释范围')
    print()
    print(r'记第 $t$ 步动作前在场量为 $R_t$，在场者当步成功、安全失败、超时的比例为 $s_t,f_t,z_t$，继续比例为 $c_t=1-s_t-f_t-z_t$。对每项分别取组间差 $\Delta$ 和两组平均 $\bar x$。')
    print()
    print(r'$$\Delta R_{t+1}=\bar c_t\Delta R_t-\bar R_t(\Delta s_t+\Delta f_t+\Delta z_t).$$')
    print()
    print(r'每一步只把此前的在场量差乘平均继续比例，再把本步三种结局的比例差分别记入下一步。用 $\bar f_t$ 乘这四项即得其对本步安全失败的贡献。另有 $\bar R_t\Delta f_t$ 为当步安全风险项。合计严格还原 $\Delta(R_t f_t)$。有一组无人到达时不定义其风险，当前记录均通过非空检查。')
    print()
    print(r'另从 $B_{351}=0$ 反推 $B_t=\mathbf{1}_{t\ge33}\bar f_t+\bar c_t B_{t+1}$。当步成功差对后续晚期安全失败的贡献是 $-\bar R_t\Delta s_t B_{t+1}$。两种递推按任务核对总量。')
    print()
    print('同一时刻到达的两群轨迹，历史动作和物体状态可能不同。成功结束项为正表示结局时序使更多轨迹继续暴露于失败风险，不说明同一条轨迹一定变慢，不能据此断言修改时间奖励会改善成功率。训练和评测均保持原奖励。')
    print()
    print('## 换为全部开局等权复算晚期安全失败')
    print()
    print('| 截止千轮 | 比较 | 净差 | 当步安全风险 | 起始权重 | 此前安全失败 | 此前成功结束 |')
    print('|---:|---|---:|---:|---:|---:|---:|')
    for a in windows:
        for key,g in compute(home,a,0).items():
            v=g['rows']['late']
            print(f"| {a} | {key} | {fmt([v.sum(),*v[:4]])} |")
    print()
    print('[递推与倒推](fresh_carry.py) · [逐项测试](test_fresh_carry.py) · [报告生成](fresh_carry_note.py)')


if __name__=='__main__':
    home=Path(sys.argv[1]).resolve()
    os.chdir(home)
    render(home,int(sys.argv[2]))

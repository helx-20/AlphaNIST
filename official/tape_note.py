"""Summarize recorded-action replays with two explicit end states: terminal, or censored."""
import sys,json
from pathlib import Path
from collections import Counter
import numpy as np


def diagnosed(p,key):
    w=p[key]
    c=np.array(w['cross'])
    assert c.shape==(6,6) and c.sum()==p['n']
    assert c[:5,:5].sum()==p['n']-w['unresolved']
    assert c[0,1:5].sum()+c[1:5,0].sum()==w['flip']
    assert w['eq']<=np.trace(c)
    return c


def observed(p,i):
    a,b=p[str(i)],p['0']
    c=diagnosed(p,'0'+str(i))
    assert list(c.sum(0))==a and list(c.sum(1))==b
    return p['0'+str(i)]['eq'],c[1:5,1:5].sum(),c[1:5,0].sum(),c[:5,5].sum()


def show(root):
    d=json.loads((root/'tape120formal.json').read_bytes())
    assert d['proof']['phase']=='formal' and d['proof']['rows']==102400
    z=d['panels']
    all_=z['all']
    p=z['old_exact']
    q=z['source']
    r=z['source0']
    assert z['both']['n']==177 and p['n']==156 and r['n']==101990 and q['n']==410
    assert len(d['detail'])==629
    for k,g in z.items():
        for i in ('01','13','12','02','03'):
            c=diagnosed(g,i)
            assert c.sum()==g['n']
    v=all_['13']
    labels=['原道第一次','任务内换道','原道第二次']
    print(f"""# 同一串动作重复执行，结局会不会变

在同一个仿真进程、同一条道、同一份初态，用完全相同的指令再做一遍，10.24 万次中有 {v['flip']:,} 次直接在成功和失败之间翻转。还有 {v['unresolved']:,} 次至少一路用完记录仍未结束。后者不能算失败，也不能算作已经复现。比较时不让模型根据新状态调整动作，因此衡量的是开环重放的敏感度。

## 原来 396 次失败中，多少可以直接考察

十万轮动态重开组六成噪声的原评测没有保存逐步动作。同批补录后，原先 396 次失败中有 177 次仍失败，156 次连步号和全部终止标志也一致。其余 219 次补录成功。另有 233 次原先成功、补录失败。这次重放的是补录保存的 4,679,676 条指令，不能重建原评测当时没有保存的动作。

| 补录来源 | 重放位置 | 步号和标志一致 | 仍失败但有变化 | 转成功 | 动作用完未结束 |
|---|---|---:|---:|---:|---:|""")
    for name,g in [('与原失败对齐的 156 次',p),('补录全部 410 次失败',q)]:
        for i,t in enumerate(labels,1):
            e,f,s,u=observed(g,i)
            assert f+s+u==g['n']
            print(f'| {name} | {t} | {e} | {f-e} | {s} | {u} |')
    print("""
## 相同指令下，哪类情况最容易变化

每条指令按当时限幅后的八维数值送入。按补录实际失败时间分组。下表两列原道复现要求与补录的步号及全部标志都相同。两次原道重放都在同一进程里，补录则在另一个进程，二者的初始材质没有逐道对账。

| 补录失败时点 | 次数 | 原道第一次复现 | 换道复现 | 原道第二次复现 | 原道两次结局相反 |
|---|---:|---:|---:|---:|---:|""")
    for k,label in [(1,'第 1 步'),(8,'第 2–8 步'),(32,'第 9–32 步'),(375,'第 33–375 步')]:
        g=z['age'+str(k)]
        print(f"| {label} | {g['n']} | {g['01']['eq']} | {g['02']['eq']} | {g['03']['eq']} | {g['13']['flip']} |")
    print("""
补录成功的 101,990 次也按相同规则接受重放。只要已经触发明确的安全失败就计入，下表把未结束单列。有些轨迹没有出现新的失败，只是没赶在原动作结束前装好。

| 补录成功后重放 | 成功 | 超力 | 越界 | 超速 | 纯超时 | 未结束 |
|---|---:|---:|---:|---:|---:|---:|""")
    for i,t in enumerate(labels,1):
        print('| '+t+' | '+' | '.join(f'{x:,}' for x in r[str(i)])+' |')
    print("""
## 两次原道执行的差异

同一进程内用固定初态、同一串真实指令，先原道执行，按任务内循环移位 137 道执行，再回到原道。每次到首次终止或补录指令末尾即停。即使步数相同，任一终止标志不同也不算完全复现。下表各列互斥。

| 逐道配对 | 双方已结束且步号标志相同 | 双方已结束且同为成功或同为失败，但有变化 | 一成一败 | 至少一路未结束 |
|---|---:|---:|---:|---:|""")
    for k,name in [('13','原道两次'),('12','原道第一次和换道')]:
        m=all_[k]
        c=diagnosed(all_,k)
        exact=m['eq']-c[5,5]
        assert exact>=0
        rest=c[:5,:5].sum()-exact-m['flip']
        assert rest>=0
        print(f"| {name} | {exact:,} | {rest:,} | {m['flip']:,} | {m['unresolved']:,} |")
    print("""
只看一成一败的试次，在双方都有动作的时间段逐步比较。位置指两次执行中装配点相对目标的三维位置之差的模，力指用于本任务判定的接触力读数之差的绝对值。首次超过各阈值的时段分别计数，不把力差与位置差相加。

| 比较 | 首次超过 | 第 1 步 | 第 2–8 步 | 第 9–32 步 | 之后 | 共同段内未超过 |
|---|---|---:|---:|---:|---:|---:|""")
    for k,name in [('13','原道两次'),('12','原道和换道')]:
        m=all_[k]
        for h,u in [('position','0.1 毫米'),('mm','1 毫米'),('force','5 牛')]:
            a,b,c,e,f=m[h+'_on_flips']
            assert a+b+c+e+f==m['flip']
            print(f"| {name} | {u} | {b} | {c} | {e} | {f} | {a} |")
    rec=[q for q in d['detail'] if q['case'] is not None]
    assert len(rec)==396
    def counts(rows):
        a=Counter()
        for row in rows:
            vals=row['tape'][1::2]
            if 5 in vals:
                a['censored']+=1
            elif sorted(k==0 for k in vals)==[False,True]:
                a['flip']+=1
            elif vals[0]==0:
                a['pass']+=1
            else:
                a['fail']+=1
        return a
    s=counts(rec)
    assert s['flip']==z['old']['13']['flip'] and s['censored']==z['old']['13']['unresolved']
    print(f"""
## 能据此判断平台误差吗

单看原来的 396 次失败，对应补录指令两次原道重放都成功 {s['pass']} 次、都失败 {s['fail']} 次、一成一败 {s['flip']} 次，另有 {s['censored']} 次至少一路没走到终局。同一仿真道的重复对照能识别执行敏感性。换道还可能改变世界位置与接触的数值计算过程。另做的材料核验显示，启动时随机写入的工件与底座摩擦在策略执行前已统一为 0.75。本次重放没有逐次记录摩擦，不能把换道分歧归给摩擦，也不能直接判定为仿真错误。

开环重放保留了原本针对另一条状态轨迹发出的后续动作。哪怕很小的偏离也可能逐步积累，实际闭环策略则可以调整。不能用重放的失败率代表策略失败率，不能将这些差异直接算到仿真平台头上，也不据此改动训练或评测成绩。

复算使用 tapeDesign120.json、tape120formal.json、tape_replay.py、tape_check.py 与 tape_note.py。短测单列。旧版读取器曾用角度阈值覆盖返回的速度上限数组，已更正并把 120 份补录的 2,150,400 个上限重新核齐。超速判定使用当时实测的速度占限值比例，原结局不变。""")


if __name__=='__main__':
    show(Path(sys.argv[1]))

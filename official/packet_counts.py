"""Split selected terminal counts into sampling and trajectory terms at fixed PPO exposure."""
import sys
from pathlib import Path
from fractions import Fraction as F
from dense_stage_note import read,TASKS
from packet_note import PARENT

NAMES={'base':('Packet','formed','mixed'),'heavy':('Joint','dbalance','dshuffle')}


def verify(root,kind,n):
    assert n in (36,2000)
    key,a,b=NAMES[kind]
    q=read(root/f'{key}Pair86U{n}.json')
    assert q['parent']==PARENT and q['updates']==n and q['solver_faults']==0
    assert q['training_steps']==n*32*8192 and q['sampled_steps']==4*q['training_steps']
    out=[]
    for name in (a,b):
        x=read(root/f'{name.capitalize()}GrowplainS80U{n}.json',q['receipts'][name])
        assert x['method']==name and x['code']==q['code'] and x['parent']==PARENT
        assert x['model']['optimizer_steps']==20*(84001+n) and x['updates']==n
        assert x['solver_faults']==0 and x['age']==84000+n
        u=x['total']
        assert u['steps']==q['sampled_steps'] and u['selected']==q['training_steps']
        assert len(u['by_task'])==5 and len(u['selected_by_task'])==2
        cols=list(zip(*u['by_task'],strict=True))
        assert tuple(map(sum,cols))==tuple(u[t] for t in ('steps','completed','failed','safety'))
        assert tuple(map(sum,u['selected_by_task']))==(u['selected']-u['selected_failures'],u['selected_failures'])
        out.append([(c,f,h,r) for (_,c,f,h),r in zip(u['by_task'],u['selected_by_task'][1],strict=True)])
    return out


def terms(a,b):
    # c=completed, f=all failures, h=safety failures, r=retained failure terminals.
    for c,f,h,r in (a,b):
        assert all(type(t) is int for t in (c,f,h,r))
        assert c>0 and 0<=r<=f<=c and 0<=h<=f
    c,f,h,r=a
    d,g,i,s=b
    observed=r-s
    expected=F(f-g,4)
    random=observed-expected
    volume=(c-d)*(F(f,c)+F(g,d))/8
    rate=(c+d)*(F(f,c)-F(g,d))/8
    safety=F(h-i,4)
    timeout=F(f-h-g+i,4)
    assert expected==volume+rate==safety+timeout and observed==volume+rate+random
    return [r,s,observed,expected,volume,rate,random,safety,timeout]


def totals(a,b):
    v=[terms(l,r) for l,r in zip(a,b,strict=True)]
    z=list(map(sum,zip(*v,strict=True)))
    assert z[2]==z[3]+z[6] and z[3]==z[4]+z[5]==z[7]+z[8]
    return v+[z]


def report(root,kind,n=2000):
    name,l,r=NAMES[kind]
    a,b=verify(root,kind,n)
    title='原训练库' if kind=='base' else '成败混合初态加七倍'
    print(f'# {title}中，平衡组和随机组的失败帧数为何不同？\n')
    values=totals(a,b)
    z=values[-1]
    def delta(t):
        if not t:
            return '一样多'
        qty=f'{abs(int(t)):,}' if int(t)==t else f'{abs(float(t)):,.2f}'
        return ('多 ' if t>0 else '少 ')+qty+' 个'
    print(f'两组各采集 {n*4*32*8192:,} 步，用 {n*32*8192:,} 步更新。'
          f'平衡组入选 {z[0]:,} 个失败终止帧，随机组入选 {z[1]:,} 个，前者比后者{delta(z[2])}。'
          f'按各自候选池的四分之一算，平衡组应比随机组{delta(z[3])}。实际抽签带来的额外差值为 {float(z[6]):+,.2f} 个。\n')
    print('每轮每卡把整列片段等分成四组，两卡共用一个均匀组号。给定当轮候选，每个失败终止帧的入选概率都是四分之一。两条策略更新后各自生成新数据，候选池的差包含此前的抽签、策略和环境轨迹分化。它不能归因于当轮分组直接滤掉某类失败。\n')
    print('各列差均为平衡减随机，单位为失败终止帧，未乘训练权重。候选差列已经除以四。完成量影响和失败率影响相加等于候选差。最后两列按结局另拆同一个候选差。合计在任务内拆分后相加，保留未舍入值。\n')
    print('| 任务 | 平衡入选 | 随机入选 | 实际差 | 候选差 | 完成量影响 | 失败率影响 | 抽签差 | 安全失败差 | 纯超时差 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for task,row in zip(TASKS+['合计'],values,strict=True):
        print('| '+' | '.join([task,f'{row[0]:,}',f'{row[1]:,}',f'{row[2]:+,}']+[f'{float(q):+,.2f}' for q in row[3:]])+' |')
    print('\n每项任务记两组候选完成数为 C₁、C₀，失败率为 p₁、p₀。完成量影响为 (C₁−C₀)(p₁+p₀)/8，失败率影响为 (C₁+C₀)(p₁−p₀)/8。抽签差等于两组各自入选失败数减去各自候选失败数的四分之一，再相减。这里只分析这两次训练的计数，评测成功率和梯度方差需另行检验。\n')
    print(f'[训练核验]({name}Pair86U{n}.json) · [平衡组]({l.capitalize()}GrowplainS80U{n}.json) · [随机组]({r.capitalize()}GrowplainS80U{n}.json) · [复算程序](packet_counts.py)')


if __name__=='__main__':
    report(Path(sys.argv[1]),sys.argv[2])

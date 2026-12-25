"""Inspect the paired budget metric and explain the order and time changes behind it."""
from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np
from stream_order import arms,CLOCK,FIRST,STOP,END
from stream_stats import tag,PAIRS,normalize,summarize,attribute,METRICS,AGES,GROUPS
from sequence_report import gate


ZH={'global':'原全局','windows':'四窗全局','tilt':'四窗倾斜','early':'提前加原全局',
    'price':'净收益全局','none':'不分裂'}
TASKS=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')
CATEGORIES=('同一时刻','左侧更早','左侧更晚','仅左侧','仅右侧')
SCALES=('原始梯度','固定 Adam 分母')


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def match(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            match(a[k],b[k])
    elif isinstance(a,list):
        for u,v in zip(a,b,strict=True):
            match(u,v)
    elif isinstance(a,float):
        assert np.isfinite(a) and np.isfinite(b)
        np.testing.assert_allclose(a,b,rtol=5.e-10,atol=5.e-12)
    else:
        assert a==b


def inspect(z):
    assert z['mode']=='formal' and z['count']==288 and z['horizon']==END
    assert z['window']==[FIRST,STOP] and z['times']==list(CLOCK)
    methods=tuple(z['arms'])
    assert methods==arms(z['early'])
    records=z['records']
    assert len(records)==576 and len({r['rng'] for r in records})==len(records)
    assert len({r['initial'] for r in records})==len(records)
    d=z['detail']
    assert tuple(d['groups'])==GROUPS and tuple(d['ages'])==AGES
    for f,k in [('reference','reference'),('openings','new'),('union','union'),('quota','quota')]:
        assert d[f]==sum(r[k] for r in records)
    assert 0<d['quota']<=288*2*8*16
    diag=np.diag(d['overlap'])
    y=np.array(d['mean'])
    a=np.array(z['measure']).reshape(3,96,17)
    np.testing.assert_allclose(y,normalize(a.sum((0,1))),rtol=1.e-9,atol=1.e-10)
    s=summarize(a,z['early'])
    match(z['stats'],s)
    entries=d['schedules']
    for i,m in enumerate(methods):
        r=entries[m]
        assert diag[i]==r['n']==sum(t['counts'][i] for t in records)
        assert r['n']+r['empty']==d['quota']
        assert abs(sum(r['steps'])*.5-r['real'][0])<1.e-7
        np.testing.assert_allclose(np.array(r['real'])/d['openings'],y[3+i*3:6+i*3])
        for group,k in [('by_age',len(AGES)-1),('by_task',len(TASKS))]:
            assert len(r[group])==k and sum(u['n'] for u in r[group])==r['n']
            for item in ('real','steps','pred'):
                np.testing.assert_allclose(r[item],np.sum([u[item] for u in r[group]],axis=0),rtol=1.e-8,atol=1.e-5)
    for i,j in PAIRS:
        key=tag(methods,i,j)
        detail=d['changes'][key]
        for group in ('by_age','by_task'):
            b=np.array([[u['real'] for u in entries[m][group]] for m in methods])
            x=(b[i]-(b[j] if j>=0 else 0.))/d['openings']
            expected=attribute(y,i,j,x)
            match(detail[group],expected)
        if j<0:
            continue
        v=np.array(detail['movement'])
        assert v.shape==(5,8) and v[0,0]==d['overlap'][i][j]==d['overlap'][j][i]
        assert v[:,0].sum()==diag[i] and v[:,1].sum()==diag[j]
        np.testing.assert_array_equal(v[0,2:5],v[0,5:8])
        match(detail['by_group'],attribute(y,i,j,(v[:,2:5]-v[:,5:8])/d['openings']))
    return methods,d,s


def pct(v,places=4):
    if v is None:
        return '未定义'
    return f'{100*v:+.{places}f}%'


def interval(x):
    if 'joint' not in x:
        return '未确认'
    a,b=x['joint']
    return f"{pct(x['value'])} [{pct(a)}, {pct(b)}]"


def cell(v):
    return f"{v:,.2f}" if v is not None else '—'


def fraction(a,b):
    return a/b if b>0 else None


def label(methods,i,j):
    return ZH[methods[i]]+' 减 '+(ZH[methods[j]] if j>=0 else ZH['none'])


def render(z):
    methods,d,s=inspect(z)
    stats=s['scales']
    schedules=d['schedules']
    h=z['early']
    print('# 不同年龄的开局同时竞争时，怎样分配副本')
    print()
    print('冻结第 72 千轮不分裂策略。每八步，各规则在同一批自然重置的原道上选源。以同样多的仿真步能得到的线性策略梯度方差为指标，负值表示更省。所有数值差都除以不分裂的指标。')
    print()
    main=tag(methods,1,0)
    if not s['invalid']:
        x=stats['raw']['differences'][main]
        print(f"**主要比较为四窗全局减原全局，原始梯度下为 {interval(x)}。**")
        print()
    if s['viable'] is None:
        print('区间所需条件不满足，未作入选判断。')
    elif s['viable']:
        print('通过[预定条件](STREAM_CN.md)的训练候选为'+'、'.join(ZH[m] for m in s['viable'])+'。冻结策略下的结果仍需真实续训检验。')
    else:
        print('没有新规则同时达到[预定条件](STREAM_CN.md)。这项试验无法证明分裂能提高 PPO 训练成功率。')
    print()
    print((f'独立早期试验选定第 {h} 步，第四组将每八个名额中的一个留给 {h}–{h+7} 步。' if h else
           '独立早期试验没有选出提前时点，第四组按预案使用净收益全局排序。')+
          '原全局覆盖 32–128 步。四窗全局只保留 32–39、64–71、96–103、121–128 步。倾斜组在这四窗按 4∶2∶1∶1 分名额。')
    print()
    print('## 规则间的直接差值')
    print()
    print('| 方案差 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for i,j in PAIRS:
        key=tag(methods,i,j)
        print('| '+label(methods,i,j)+' | '+' | '.join(interval(stats.get(k,{}).get('differences',{}).get(key,{})) for k in METRICS)+' |')
    print()
    print('表内为估计值和同时 95% 区间。每列八项为一组。按三组各 96 个双卡批次独立有放回重抽 10,000 次，同批内的八次排名、共享后缀和各规则始终一起抽取。每次先汇总总量再算比值与乘积。')
    print()
    print('新规则须在原始梯度下同时优于不分裂和原全局。倾斜组还须优于四窗全局。以上每项同时区间的上端均须低于零，且固定 Adam 分母下任何对应项的下端都不能高于零。')
    print()
    print('## 副本代价与抵消量')
    print()
    c,v,a=d['mean'][:3]
    print(f"在第 352–415 步，共记 {d['openings']:,} 个候选新开局和 {d['reference']:,} 个参照新开局。"
          f"每组可用 {d['quota']:,} 个名额。四组按来源和时点合并，实测了 {d['union']:,} 个不同的副本。")
    print()
    print('| 规则 | 副本数 | 空缺 | 原道剩余总步 | 副本总步 | 平均后缀步数 | 每个新开局增加的步数 | 原始方差节省比例 | 抵消步数代价所需比例 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in methods:
        u=schedules[m]
        steps,g,_=u['real']
        q=steps/d['openings']
        print(f"| {ZH[m]} | {u['n']:,} | {u['empty']:,} | {u['steps'][0]:,.0f} | {u['steps'][1]:,.0f} | {cell(fraction(steps,u['n']))} | {q:.4f} | {pct(fraction(g/d['openings'],v))} | {pct(q/(q+c))} |")
    print()
    print(f'参照开局平均长度 C 为 {c:.3f} 步。G 为按全体候选新开局摊薄的方差节省量，V 为参照方差，D 为按同一分母分摊的两路平均剩余步数。固定预算的相对变化为 $(1+D/C)(1-G/V)-1$，故 $G/V$ 要超过 $D/(C+D)$ 才能划算。')
    print()
    print('## 同一步数能换来多少方差节省')
    print()
    print('| 规则 | 预测平均剩余步数 | 实测平均剩余步数 | 预测原始节省量每步 | 实测原始节省量每步 | 原始尺度收支持平所需每步节省量 |')
    print('|---|---:|---:|---:|---:|---:|')
    for m in methods:
        r=schedules[m]
        pred,cost=r['pred'],r['real']
        z=[fraction(pred[0],r['n']),fraction(cost[0],r['n']),fraction(pred[1],pred[0]),
           fraction(cost[1],cost[0]),fraction(v,c+cost[0]/d['openings'])]
        print('| '+ZH[m]+' | '+' | '.join(cell(x) for x in z)+' |')
    print()
    print('每步节省量按总节省量除以总后缀成本。预测沿用打分器训练时的目标和尺度，实测包括本段共同前缀的变化。两者的误差包含目标定义差异。持平线为 $V/(C+D)$，不同方案的 D 可以不同。')
    print()
    print('## 哪些开局或时刻发生了变化')
    print()
    print('| 规则差 | 同时入选 | 左侧更早 | 左侧更晚 | 仅左侧 | 仅右侧 |')
    print('|---|---:|---:|---:|---:|---:|')
    for i,j in PAIRS:
        if j<0:
            continue
        r=d['changes'][tag(methods,i,j)]
        a=np.array(r['movement'])
        print('| '+label(methods,i,j)+' | '+' | '.join(f'{x:,.0f}' for x in np.maximum(a[:,0],a[:,1]))+' |')
    print()
    print('同一开局同一时刻只采一份副本，互减时完全抵消。下表分解四窗全局减原全局的差值。左侧是四窗全局，右侧是原全局。')
    print()
    print('| 开局类型 | 两侧后缀总步数差 | 原始方差指标贡献 | 固定 Adam 分母后贡献 |')
    print('|---|---:|---:|---:|')
    e=d['changes'][main]
    for i,k in enumerate(CATEGORIES):
        r=e['movement'][i]
        print(f'| {k} | {r[2]-r[5]:+,.1f} | '+' | '.join(pct(e['by_group'][m][i] if e['by_group'][m] else None) for m in METRICS)+' |')
    print()
    print('步数按原道和副本剩余步数的均值计。每一行的成本差乘两侧剩余方差的均值，再减节省量差乘两侧总成本的均值，以不分裂指标为分母。各行之和等于直接比较的差值。')
    for group,title,fields in [('by_task','任务',TASKS),('by_age','已走步数',[f'{x}–{y-1}' for x,y in zip(AGES,AGES[1:])])]:
        print()
        print(f'## 按{title}查看副本数、步数及原始方差贡献')
        print()
        print('| '+title+' | '+' | '.join(ZH[m] for m in methods)+' |')
        print('|---|---:|---:|---:|---:|')
        for idx,name in enumerate(fields):
            def item(m,i):
                row=schedules[m][group][idx]
                p=d['changes'][tag(methods,i,-1)][group]['raw']
                return f"{row['n']:,} / {row['real'][0]:,.1f} / {pct(p[idx] if p else None)}"
            print('| '+name+' | '+' | '.join(item(m,i) for i,m in enumerate(methods))+' |')
        print()
        print('每格按顺序列出副本数、两路平均剩余步数之和、对相对不分裂的指标变化的贡献。最后一项按列可加。')
    print()
    print('各方案均使用相同的原道开局流，单独预留副本道。这里计入副本所用步数，未重现副本改变后续开局队列的反馈。每条路径截至第一次终止，共同前缀只重算所在 32 步段的优势。估计依赖给定前缀后两路独立、同分布等近似。区间不包含梯度中心、预测器训练或策略训练的波动。')
    print()
    print('[设计](STREAM_CN.md) · [早期判断](EARLY_FORK_RESULT_CN.md) · [双卡汇总](stream76formal.json) · [原件重建](stream_evidence.py) · [区间复算](stream_stats.py)')


def run(root):
    src=root/'early76formal.json'
    trial=root/'stream76pilot.json'
    z=json.loads((root/'stream76formal.json').read_bytes())
    assert z['trial']==digest(trial) and z['decision']==digest(src)
    assert z['early']==gate(json.loads(src.read_bytes()))
    t=json.loads(trial.read_bytes())
    assert t['mode']=='pilot' and t['count']==4 and t['max_gap']<.001
    for k in ('version','policy','head','pin','risk','table','nets','fit','material'):
        assert t[k]==z[k]
    render(z)


if __name__=='__main__':
    run(Path(sys.argv[1]))

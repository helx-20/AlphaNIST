"""Render online training measures independently of the five-bank policy comparisons."""
import json,sys
from pathlib import Path
import numpy as np
from fresh_mass import STAT,KIND,GROUP
from fresh_read import CODES,receipts,CELL,MILD,BANK,HISTORY,HALF,LAST

BANDS=['过去全胜','混合，未加份','加 1 份','加 2–3 份','加 ≥4 份','过去全败']
TASKS=['大齿轮','16 毫米销','12 毫米销','8 毫米杆','RJ45']


def read(home,k,line):
    doc=json.loads((home/f'freshMass103{k}{line}.json').read_bytes())
    r,inputs=receipts(k,line)
    assert doc['inputs']==inputs and doc['actor']==r['model']['sha']
    assert doc['age']==k and doc['line']==line and doc['min_per_tick']>0
    assert doc['split']==HALF and doc['last']==LAST
    assert doc['bank']==BANK and doc['cells']==CELL and doc['copies']==MILD
    assert doc['history']=={str(k):v for k,v in HISTORY.items()}
    assert doc['weight']==['draw','tick'] and doc['groups']==list(GROUP)
    assert doc['columns']==list(STAT) and doc['labels']==list(KIND)
    a=np.array(doc['values'])
    b=np.array(doc['denominators'])
    n=np.array(doc['slots'])
    t=np.array(doc['task_mass'])
    assert n.shape==t.shape==(5,6) and n.sum()==262144
    np.testing.assert_allclose(t,.2*n/n.sum(1)[:,None],rtol=0,atol=1e-11)
    assert a.shape==(2,2,5,6,11) and np.isfinite(a).all() and (a>=0).all()
    np.testing.assert_allclose(a[...,3],a[...,6:].sum(-1),rtol=2e-10,atol=1e-13)
    assert np.array_equal(a[0,...,:3],a[1,...,:3])
    assert np.array_equal(a[0,...,0].sum((1,2)),b[0])
    assert np.array_equal(b[1],[HALF+1,LAST-HALF])
    for field,idx in [('draws',0),('fresh_failures',2)]:
        assert a[0,...,idx].sum()==sum(v[field] for v in doc['ranks'])
    assert (a[0,...,0]-a[0,...,1]).sum()==sum(v['read'] for v in doc['ranks'])
    return dict(a=a,b=b,t=t,n=n)


def row(w,axis=1,half=slice(None),task=slice(None),band=slice(None)):
    a,b,t,n=(w[k] for k in ('a','b','t','n'))
    p=float(t[task,band].sum())
    y=a[axis,half,task,band,:].reshape(-1,len(STAT)).sum(0)
    den=float(b[axis,half].sum())
    assert p>0 and den>0 and y[3]>0 and y[4]>0
    rates=y[7:]/den*100
    return dict(p=p,n=int(n[task,band].sum()),mass=y[3]/den/p,ess=y[3]**2/y[4],
                draws=int(y[0]),fresh=int(y[1]),failed=int(y[2]),
                rate=rates.sum()/p,paid=rates.sum(),pieces=rates,ratio=100*y[7:].sum()/y[3],
                fail_ess=y[7:].sum()**2/y[5] if y[5]>0 else 0.)


def render(home,end):
    assert end in [92,96,100]
    print('# 把三组从头开局折到同样的训练初态')
    print()
    print('P 沿用原库，M 向历史上有成有败的初态加一倍，MR 还允许从上次安全失败前八步重开。以下只计算从头走的结局。训练时的策略和环境随时间变化，**这里的失败率不能替代五库评测**。')
    print()
    print('按[事先说明的口径](FRESH_MASS_CN.md)，每一时刻把两卡合并。每个从头开局按原库目标概率除以抽样概率，有档仍从头时再乘二。先除以该时刻全部开局数，再等权平均各时刻。最后 350 步不计新开局。按开局总数直接算和按实际权重和归一的两列用来检查敏感性。')
    print()
    print('各项失败率和贡献均用百分数，差值用百分点，负号表示失败减少。所有分组都按原库第 76–84 千轮记录冻结，加份按每槽在原来一份之上多拿的份数分类。')
    print()
    data={k:{c:read(home,k,c) for c in CODES} for k in range(88,end+1,4)}
    master=data[88]['P']
    assert all(np.array_equal(z['n'],master['n']) for lines in data.values() for z in lines.values())
    curr=data[end]
    x,y,z=(row(v) for v in curr.values())
    x4,y4,z4=(row(v,band=4) for v in curr.values())
    print(f"**第 {end-4}–{end} 千轮**，三组折回原库的失败率依次为 {x['rate']:.4f}%、{y['rate']:.4f}%、{z['rate']:.4f}%。加份相对原库的总差是 {y['paid']-x['paid']:+.4f} 个百分点，其中额外加至少四份的 {x4['n']:,} 个槽贡献了 {y4['paid']-x4['paid']:+.4f} 个百分点，其他槽合计 {(y['paid']-x['paid'])-(y4['paid']-x4['paid']):+.4f} 个百分点。")
    print()
    print(f"在加份的基础上重开，总差是 {z['paid']-y['paid']:+.4f} 个百分点，其中这批额外加至少四份的槽贡献了 {z4['paid']-y4['paid']:+.4f} 个百分点，其他槽合计 {(z['paid']-y['paid'])-(z4['paid']-y4['paid']):+.4f} 个百分点。两处比较都是按发生失败的初态归账，无法识别在某个槽多练对其他槽的影响。")
    print()
    print('## 三条训练线的从头开局')
    print()
    print('| 窗口（千轮） | 组 | 实际失败数 | 各时刻等权 | 1–8 步安全 | 9–32 步安全 | 之后安全 | 纯超时 | 按开局数 | 按实测质量归一 |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,lines in data.items():
        for c,w in lines.items():
            u=row(w)
            fields=[u['rate'],*u['pieces'],row(w,axis=0)['rate'],u['ratio']]
            print(f"| {k-4}–{k} | {c} | {u['failed']:,} | "+' | '.join(f'{v:.4f}' for v in fields)+' |')
    print()
    print('## 差值来自哪些初态')
    print()
    print('层内三列先按实测权重和归一，括号内改用已知的该层原库质量，均为百分数。后者与最后三列相对应，有限样本的实测质量若偏高，括号内估计可能超过 100%，不作截断。最后三列是该层对总体失败率之差的贡献，分母包含全部初态，各层可相加。')
    print()
    print('| 截止千轮 | 历史层 | 槽数 | P 层内 | M 层内 | MR 层内 | M−P 贡献 | MR−M 贡献 | MR−P 贡献 |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    def compare(f):
        p,m,r=f
        return m-p,r-m,r-p
    for k,lines in data.items():
        summed=np.zeros(3)
        for g,name in [*enumerate(BANDS),(slice(None),'合计')]:
            u=[row(w,band=g) for w in lines.values()]
            delta=compare([v['paid'] for v in u])
            if type(g) is int:
                summed+=delta
            else:
                np.testing.assert_allclose(summed,delta,rtol=0,atol=1e-11)
            print(f"| {k} | {name} | {u[0]['n']:,} | "+' | '.join(f"{v['ratio']:.3f}（{v['rate']:.3f}）" for v in u)+' | '+' | '.join(f'{v:+.5f}' for v in delta)+' |')
    print()
    print('## 失败发生的阶段')
    print()
    print('各单元格为该类失败对整段失败率之差的贡献，单位为百分点。首列合并前两档安全失败。这里只比较各阶段结束的次数，无法从差值判断同一局是否变成更晚失败。')
    print()
    print('| 截止千轮 | 比较 | 前 32 步安全 | 第 33 步起安全 | 纯超时 | 总差 |')
    print('|---:|---|---:|---:|---:|---:|')
    for k,lines in data.items():
        for hi,lo in [('M','P'),('MR','M'),('MR','P')]:
            a,b=[row(lines[h]) for h in (hi,lo)]
            d=a['pieces']-b['pieces']
            assert abs(d.sum()-(a['paid']-b['paid']))<1e-10
            print(f"| {k} | {hi}−{lo} | {d[:2].sum():+.5f} | {d[2]:+.5f} | {d[3]:+.5f} | {d.sum():+.5f} |")
    print()
    print('## 同一口径按任务分开')
    print()
    print('每个任务只取自己的原始训练初态，五个任务失败率的平均等于上表总体值。')
    print()
    print('| 截止千轮 | 任务 | P | M | MR | M−P | MR−M | MR−P |')
    print('|---:|---|---:|---:|---:|---:|---:|---:|')
    for k,lines in data.items():
        for j,name in enumerate(TASKS):
            r=[row(w,task=j)['rate'] for w in lines.values()]
            print(f'| {k} | {name} | '+' | '.join(f'{v:.4f}' for v in r)+' | '+' | '.join(f'{v:+.4f}' for v in compare(r))+' |')
    print()
    print('## 核对原始质量和集中程度')
    print()
    print('每格前后两个数分别是中途刷新抽样表之前和之后。质量比为从头开局实测权重相对该层已知目标质量的倍数。有效数为计入贡献的权重和平方除以平方和，只描述集中程度。全败层只有 73 个槽，不能把反复抽取看成独立初态。')
    for k,lines in data.items():
        print()
        print(f'### {k-4}–{k} 千轮')
        print()
        print('| 组 | 历史层 | 抽到 | 从头 | 从头失败 | 质量比 | 有效开局数 | 有效失败数 |')
        print('|---|---|---:|---:|---:|---:|---:|---:|')
        for c,w in lines.items():
            for g,name in enumerate(BANDS):
                z=[row(w,band=g,half=h) for h in (0,1)]
                def cell(col):
                    return ' / '.join((f'{v[col]:.4f}' if col=='mass' else f'{v[col]:,.0f}') for v in z)
                print(f'| {c} | {name} | '+' | '.join(cell(i) for i in ('draws','fresh','failed','mass','ess','fail_ess'))+' |')
    print()
    print('这些数由各组实际经历的开局、历史和随后更新共同决定。权重只折回了当次抽槽和是否读档的概率。重复尝试、随策略变化的存档、不同训练路径以及每个时刻空出的道均保持原样，不能把差值解释成固定策略上的因果效应。')
    print()
    for k in data:
        print(f'- 第 {k} 千轮汇总  '+ ' · '.join(f'[{c}](freshMass103{k}{c}.json)' for c in CODES))
    print('- [原始记录核对](fresh_read.py) · [权重计算](fresh_mass.py) · [边界测试](test_fresh_mass.py)')


if __name__=='__main__':
    home=Path(sys.argv[1]).resolve()
    import os
    os.chdir(home)
    render(home,int(sys.argv[2]))

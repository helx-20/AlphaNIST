"""Rebuild the 12 paired contrasts per split and display the two factors in the cost."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np
from moment_law import NAMES,solve
from moment_stats import analyze,estimates,PAIRS
from moment_replay import HASHES

LABELS=('现行','均匀','旧平','新平','新序')
SAMPLES={'fit':'建表','review':'首次留出','holdout':'再次留出'}
FIRST='667657d5f1db212be087198333364f7aab87d9c162d4149e44e7d62e781da927'


def close(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            close(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y,strict=True):
            close(a,b)
    elif type(x)==float:
        assert np.isfinite(x) and np.isclose(x,y,rtol=2.e-10,atol=1.e-12),(x,y)
    else:
        assert x==y


def verify(base,d):
    assert d['mode'] in ('review','both') and list(d['names'])==list(NAMES)
    names=tuple(SAMPLES)[:2+(d['mode']=='both')]
    assert tuple(d['data'])==names and d['start_digests']==len(names)*576
    bins=d['model']['bins']
    vals,sol=solve(*[np.array([b[k] for b in bins]) for k in ('A','B','floor')])
    close(sol,d['model']['solution'])
    np.testing.assert_allclose(vals,[b['new'] for b in bins],atol=1.e-12)
    assert sum(b['size'] for b in bins)==d['size']==262144
    for n,item in d['inventory'].items():
        assert n in NAMES and item['minimum']>=.5 and len(item['tasks'])==5
        assert abs(sum(item['tasks'])-1)<1.e-10 and abs(item['mass']-1)<1.e-10
    for j,(key,t) in enumerate(d['data'].items()):
        f=base/t['file']
        assert f.parent==base and sha256(f.read_bytes()).hexdigest()==t['sha']
        if j<2:
            assert t['sha']==HASHES[j]
        src=json.loads(f.read_bytes())
        assert [src[k] for k in ['policy','table']]==[d['policy'],d['table']]
        assert src['center']['sha']==d['center']
        a=np.array(t['totals'])
        assert a.shape==(288,16) and a[:,0].sum()==t['n']==src['detail']['reference']
        np.testing.assert_allclose(a[:,:4],np.array(src['measure'])[:,:4],atol=1.e-9,rtol=1.e-11)
        mu,v,delta,ok=estimates(a.sum(0,keepdims=True))
        assert ok.all()
        detail=t['influence']
        assert sum(b['n'] for b in detail['bins'])==t['n']
        for i,name in enumerate(NAMES):
            info=detail['names'][name]
            np.testing.assert_allclose(mu[0,i],[x['sum']/t['n'] for x in info['contributions']],rtol=1.e-10)
            if i in (0,3):
                total=sum(np.array([x['sum'] for x in b[name]]) for b in detail['bins'] if b['n'])
                np.testing.assert_allclose(mu[0,i]*t['n'],total,rtol=1.e-10)
        if not j:
            assert np.isclose(v[0,3,0],sol['objective'],rtol=1.e-11)
            assert sum(b['train'] for b in bins)==t['n']
        else:
            close(t['comparison'],analyze(a))
    if d['mode']=='both':
        assert d['candidate'] is all(d['data'][k]['comparison']['passed'] for k in names[1:])
        first=base/'moment76review.json'
        assert sha256(first.read_bytes()).hexdigest()==FIRST
        earlier=json.loads(first.read_bytes())
        for k in ['policy','table','center','size','names','model','inventory']:
            close(d[k],earlier[k])
        for k in names[:2]:
            close(d['data'][k],earlier['data'][k])
    else:
        assert d['candidate'] is None


def pct(v):
    return f'{v*100:+.3f}%'


def fmt(item):
    lo,hi=item['joint']
    return f"{pct(item['relative'])} [{100*lo:+.3f}, {100*hi:+.3f}]"


def rs(t):
    a=np.array(t['totals']).sum(0)
    return a[1:].reshape(5,3)/a[0]


def frac(rec):
    return rec['max']/rec['abs'] if rec['abs'] else 0.


def lead(key,t):
    comp=t['comparison']
    print(f"## {SAMPLES[key]}\n")
    print(f"共 {t['n']:,} 个开局，涉及 {t['distinct']:,} 个不同槽。每批两卡合并，三段各 96 批。")
    if not comp['valid']:
        print(f"本批不能判断，记录原因 {comp['reason']}。\n")
        return
    assert comp['family']==12 and comp['draws']==10000 and not comp['invalid']
    print(f"同批重抽 10,000 次，以下 12 项共用 95% 同时区间，临界值 {comp['critical']:.5f}。全部差值除以同一列的**现行**方差成本，负值有利于左侧。\n")
    print('| 差值 | 原始梯度 | 固定 Adam 分母 |')
    print('|---|---:|---:|')
    for a,b in PAIRS:
        x=comp['differences'][NAMES[a]+'_minus_'+NAMES[b]]
        print(f"| {LABELS[a]} − {LABELS[b]} | {fmt(x['raw'])} | {fmt(x['adam'])} |")
    mu=rs(t)
    factor=mu/mu[0]
    j=factor[:,:1]*factor[:,1:]
    print('\n**步数与单局二阶矩分开看**\n')
    print('| 抽样 | 平均步数 | 步数变化 | 每局原始项变化 | 每局固定分母项变化 | 等步数原始变化 | 等步数固定分母变化 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name,vals,ratio,obj in zip(LABELS,mu,factor,j,strict=True):
        print(f'| {name} | {vals[0]:.3f} | '+' | '.join(pct(x-1) for x in [*ratio,*obj])+' |')
    print('\n两个因子相乘得到等步数指标。每局二阶矩包含重要性权重和中心校正。用均匀组自身作分母，'
          f'现行相对均匀为 {pct(1/j[1,0]-1)}、{pct(1/j[1,1]-1)}，'
          f'新平相对均匀为 {pct(j[3,0]/j[1,0]-1)}、{pct(j[3,1]/j[1,1]-1)}。这四个换分母的数只作描述。\n')
    print('| 抽样 | 抽样质量估计 | 目标质量估计 | 换表有效开局数 | 单局占原始项最大比重 | 单局占固定分母项最大比重 |')
    print('|---|---:|---:|---:|---:|---:|')
    for name,lbl in zip(NAMES,LABELS,strict=True):
        s=t['influence']['names'][name]
        _,a,b=s['contributions']
        print(f"| {lbl} | {s['mass']:.5f} | {s['target']:.5f} | {s['effective']:,.0f} | {frac(a):.3%} | {frac(b):.3%} |")
    print()


def describe(base,d):
    verify(base,d)
    data=d['data']
    print('# 用梯度二阶矩调整全库开局概率\n')
    intro={'review':'首次留出支持进入复查。' if data['review']['comparison']['passed'] else '首次留出没有通过。',
           'both':'两批均通过冻结验证的入围条件。' if d['candidate'] else '未满足两批共同的入围条件。'}
    print('**'+intro[d['mode']]+'**')
    for k,t in list(data.items())[1:]:
        if t['comparison']['valid']:
            pair=t['comparison']['differences']['fitted_minus_current']
            print(f"{SAMPLES[k]}中，新表相对现行表的等步数方差变化为 {pct(pair['raw']['relative'])}，固定 Adam 分母下为 {pct(pair['adam']['relative'])}。")
    print('按登记条件，只有两批均通过才进入直接仿真。这里预测的是同一策略、同样仿真步数下的梯度方差变化，不能由此推出续训成功率。\n')
    print('[预先登记的公式与判据](PROPOSAL_MOMENT_CN.md) · [首轮汇总](moment76review.json)'+(' · [含第二轮的完整汇总](moment76both.json)' if d['mode']=='both' else '')+'\n')
    print('策略冻结在第 72,000 轮。只使用每卡 256 条从不分裂的参照道，取第 352–415 步出生并跟到首次终止的开局。按全库现行抽样概率分档，所有任务一起切。均匀按全库槽数分配。旧平保留现行档总概率，档内均分。新平用建表批拟合各档概率，档内均分。新序与新平各档总量相同，档内先留均匀底座再按旧概率超出底座的部分分配。各组都按真实抽样概率校正到五任务等权。\n')
    for key,t in list(data.items())[1:]:
        lead(key,t)
    print('## 开局概率怎么变\n')
    print('| 抽样 | 大齿轮 | 16 毫米 | 12 毫米 | 8 毫米 | RJ45 | 最小概率 × 槽数 | 最大校正权重 | 与现行的总变差 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for n,lbl in zip(NAMES,LABELS,strict=True):
        m=d['inventory'][n]
        print(f'| {lbl} | '+' | '.join(f'{i:.2%}' for i in m['tasks'])+f" | {m['minimum']:.4f} | {m['max_weight']:.4f} | {m['tv']:.3%} |")
    print('\n'+' | '.join(['| 旧概率由低到高','槽数','建表局数','平均步数','现行份额','新平份额','新平权重上界',*[SAMPLES[k]+'局数' for k in list(data)[1:]],'留出最大单局占档内原始项 |']))
    print('|---|'+'---:|'*(len(data)+6))
    for i,b in enumerate(d['model']['bins']):
        assert b['train']==data['fit']['influence']['bins'][i]['n']
        t=data['fit']['influence']['bins'][i]['current'][0]['sum']/b['train']
        cap=d['inventory']['uniform']['max_weight']*b['size']/(d['size']*b['new'])
        rows=[s['influence']['bins'][i] for s in list(data.values())[1:]]
        z=max((frac(x['fitted'][1]) for x in rows if x['n']),default=0.)
        print(f"| {i+1} | {b['size']:,} | {b['train']:,} | {t:.2f} | {b['old']:.3%} | {b['new']:.3%} | {cap:.4f} | "+' | '.join(f"{x['n']:,}" for x in rows)+f' | {z:.2%} |')
    print(f"\n建表共 {data['fit']['n']:,} 个开局，涉及 {data['fit']['distinct']:,} 个槽。平均步数按该档建表开局直接平均。权重上界按全库最大目标槽概率除以该档新概率计算。最大贡献按绝对值计算，各留出集取较大值。分档可有少数高贡献局，不能把总开局数当作每档的有效样本量。")
    m=d['inventory']['fitted']
    print('\n## 对分裂意味着什么\n')
    print('固定同一状态，开局重要性权重平方随换表改变。按现行表抽开局，这个倍数的第 1、10、50、90、99 百分位分别为 '
          +'、'.join(f'{v:.3f}' for v in m['priority'])+f"。有 {m['doubled']:.2%} 的概率质量至少翻倍，{m['halved']:.2%} 至多为原来一半。只有分裂的预计节省项按这个倍数变化，副本步数代价不跟着乘。实际入选要重新算当时的候选名单、重置数和排名，不能把两种节省相加。\n")
    print('## 适用范围\n')
    print('- 用旧表样本换算，假设给定开局的后续分布不随换表改变。新仿真中的材质、出生时刻和截断历史都可能改变。')
    print('- 换表有效开局数为换表倍率之和的平方除以平方和。目标质量估计沿用原始校正权重。参照道没有成败标签，未以局长推断失败。')
    print('- 区间在每个留出集内同时覆盖预定的 12 项，不覆盖建表、两个共享中心的估计误差或训练随机性。未计入价值函数、实际 Adam 更新和后续策略变化。')
    print('- [已登记的分裂续训](SPRINT_CN.md)沿用原开局分布。')


if __name__=='__main__':
    root=Path(sys.argv[1])
    name=sys.argv[2]
    assert name in ('review','both')
    f=root/('moment76'+name+'.json')
    if name=='review':
        assert sha256(f.read_bytes()).hexdigest()==FIRST
    describe(root,json.loads(f.read_bytes()))

"""Separate changes in task proportions from reweighting starts within tasks."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from global_diversity import NAMES, TASKS, TITLES

LAWS=['uniform','mix','within','full']
CONTROL='flatplain'


def ratios(task,q):
    """Return the four density ratios to the same uniform-over-slots reference."""
    n=len(task)
    assert task.shape==q.shape==(n,) and q.min()>0 and abs(q.sum()-1)<1.e-10
    counts=np.bincount(task)
    assert counts.min()>0
    u=counts/n
    v=np.bincount(task,weights=q)
    mix=(v/u)[task]
    full=q*n
    x=np.stack([np.ones(n),mix,full/mix,full])
    assert np.isfinite(x).all() and x.min()>0
    for row,target in zip(x,(u,v,u,v),strict=True):
        np.testing.assert_allclose(np.bincount(task,weights=row)/n,target,atol=1.e-10,rtol=0)
    return x


def pieces(task,q,h):
    assert h.shape==(3,len(task)) and h.min()>=0 and np.all(h[0]>=h[1]+h[2])
    return np.array([[np.bincount(task,weights=r*y) for y in h] for r in ratios(task,q)])


def contributions(x):
    """Unadjusted main differences plus interaction, alongside the two-order averages."""
    u,t,w,f=x
    cross=f-t-w+u
    res=dict(total=f-u,mix=t-u,within=w-u,cross=cross,
             average_mix=((t-u)+(f-w))/2,average_within=((w-u)+(f-t))/2)
    np.testing.assert_allclose(res['total'],res['average_mix']+res['average_within'],rtol=0,atol=1.e-12)
    np.testing.assert_allclose(res['total'],res['mix']+res['within']+cross,rtol=0,atol=1.e-12)
    return res


def reduce(values):
    # Axes: distribution, (draws, unsafe, timeout), task. A pooled denominator for each distribution.
    assert values.shape[:2]==(4,3) and values.ndim==3 and values.min()>=0
    assert np.all(values[:,0]+1.e-8>=values[:,1]+values[:,2])
    denom=values[:,0].sum(1)
    assert denom.min()>0
    classes=np.stack([values[:,1]+values[:,2],values[:,1],values[:,2]],axis=1)/denom[:,None,None]
    rates=classes.sum(2)
    z=contributions(classes)
    d=contributions(rates)
    for key,v in z.items():
        np.testing.assert_allclose(v.sum(1),d[key],rtol=0,atol=1.e-12)
        np.testing.assert_allclose(v[0],v[1]+v[2],rtol=0,atol=1.e-12)
    return dict(weights=values.tolist(),rates=rates.tolist(),
                difference={k:v.tolist() for k,v in d.items()},by_task={k:v.tolist() for k,v in z.items()})


def check(win,out):
    assert list(out)==list(win['methods'])
    for m,row in out.items():
        a=np.array(row['weights'])
        assert a.shape==(4,3,5) and reduce(a)==row
        np.testing.assert_array_equal(a[0],win['by_task'])
        np.testing.assert_allclose(a[-1].sum(1),win['methods'][m]['details'][3],rtol=1.e-10,atol=1.e-10)
        np.testing.assert_allclose(row['rates'][0],win['methods'][CONTROL]['expected'],rtol=0,atol=1.e-10)
        np.testing.assert_allclose(row['rates'][-1],win['methods'][m]['expected'],rtol=0,atol=1.e-10)
        if m==CONTROL:
            np.testing.assert_allclose(a,np.broadcast_to(a[0],a.shape),rtol=1.e-10,atol=1.e-10)


def run(folder,ref):
    import torch
    from uniform_transfer import METHODS, BANK, OFFICIAL, inputs, readings, batches
    torch.set_num_threads(2)
    raw=ref.read_bytes()
    d=json.loads(raw)
    n=d['budget']
    assert n in (36,5000) and d['bank']==BANK and d['parent']==OFFICIAL
    assert d['control']==CONTROL and d['tasks']==TASKS
    task,_,p,q=inputs(folder)
    common,donors,sources=readings(folder,n,p,q)
    assert sources==d['sources'] and d['size']==len(task)
    windows={}
    for age,w in d['windows'].items():
        hist=np.zeros((3,len(task)),dtype=np.int64)
        sums={m:np.zeros((4,3,len(TASKS))) for m in METHODS}
        for (record,h),truth in zip(batches(common,donors,w['first'],w['last']),w['periods'],strict=True):
            assert truth==record
            hist+=h
            for m in METHODS:
                dist=donors[m][1][record['versions'][m]]
                sums[m]+=pieces(task,dist,h)
        assert sha256(hist.astype('<i8').tobytes()).hexdigest()==w['tally']
        windows[age]={m:reduce(a) for m,a in sums.items()}
        check(w,windows[age])
    return dict(source=sha256(raw).hexdigest(),budget=n,tasks=TASKS,fields=d['fields'],laws=LAWS,windows=windows)


def signed(x):
    return ('0.000' if abs(x)*100<.0005 else f'{x*100:+.3f}').replace('-','−')


def render(folder):
    from uniform_transfer_note import verify
    baseline=verify(folder)
    s=json.loads((folder/'uniformFactor63.json').read_bytes())
    assert s['source']==sha256((folder/'uniformTransfer63.json').read_bytes()).hexdigest()
    assert s['budget']==5000 and s['tasks']==TASKS and s['laws']==LAWS and s['fields']==baseline['fields']
    assert list(s['windows'])==list(baseline['windows'])
    for age,w in baseline['windows'].items():
        check(w,s['windows'][age])
    last=s['windows']['59']
    labels=dict(NAMES,pooltree='固定风险（两组相同）')
    print('# 多遇到的失败来自任务比例，还是任务内的开局选择？\n')
    print('对同一批均匀 PPO 的完整开局重新加权。比较全库均匀、只换任务份额、只换任务内分布、完整抽样表。'
          '只用当时已经生成的表，换表当步沿用前一版。以下只估计每次开局遇到失败的概率，'
          '保持策略、开局时间和结局不变，不含分裂副本，无法由此推断新策略能提高多少。\n')
    print('## 最后一千轮的预计失败率\n')
    print('| 抽样表来源 | 全库均匀 | 只换份额 | 只换任务内分布 | 完整表 | 总差 | 份额单独变化 | 任务内单独变化 | 交互项 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m,row in last.items():
        a=row['difference']
        print(f'| {labels[m]} | '+' | '.join(f'{r[0]:.3%}' for r in row['rates'])+' | '+
              ' | '.join(signed(a[k][0]) for k in ('total','mix','within','cross'))+' |')
    print('\n后四列用百分点表示。交互项等于完整表减去两个单改版本再加均匀表。'
          '若只相加两个单改版本的增量，正交互会漏算，负交互会多算。\n')
    print('## 将交互项平分给两部分\n')
    print('先换任务份额和后换任务份额各算一次，取两种顺序的平均。任务内分布也同样处理。'
          '下表每格按“份额 / 任务内”给出两项贡献，单位为百分点，两者之和为该段的总差。\n')
    print('| 抽样表来源 | 至 55,000 | 至 56,000 | 至 57,000 | 至 58,000 | 至 59,000 | 末段安全失败 | 末段纯超时 |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    def pair(row,i):
        return ' / '.join(signed(row['difference'][k][i]) for k in ('average_mix','average_within'))
    for m,row in last.items():
        print(f'| {labels[m]} | '+' | '.join([pair(w[m],0) for w in s['windows'].values()]+
                                             [pair(row,i) for i in (1,2)])+' |')
    print('\n## 末段各任务对全库失败率变化的贡献\n')
    print('每项都用整批加权开局总数作分母。五项之和等于全库变化，单位为百分点，显示值有舍入。\n')
    print('| 抽样表来源 | '+' | '.join(TITLES)+' | 总差 |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for m,row in last.items():
        print(f'| {labels[m]} | '+' | '.join(signed(x) for x in row['by_task']['total'][0])+
              ' | '+signed(row['difference']['total'][0])+' |')
    print('\n## 计算方法\n')
    print(r'全库有 $N$ 个初态，任务 $t$ 有 $n_t$ 个。令 $Q_t=\sum_{i\in t} q_i$，'
          r'四种开局概率分别为 $1/N$、$Q_t/n_t$、$(n_t/N)q_i/Q_t$ 和 $q_i$。'
          '任务份额保持原样时沿用全库槽数比例，各任务略有差异。'
          '每段汇总所有开局，用对应概率除以 $1/N$ 加权，再以加权失败数除以加权开局数。'
          '这是原训练记录上的诊断，训练没有按任务设配额。'
          '固定风险两条使用同一张表。筛选和复核均不根据这张表改变方法。\n')
    print('[共同开局与风险排序](UNIFORM_TRANSFER_CN.md) · [分解原数](uniformFactor63.json) · [计算](uniform_factor.py)')


if __name__=='__main__':
    if len(sys.argv)==3:
        assert sys.argv[2]=='render'
        render(Path(sys.argv[1]))
    else:
        assert len(sys.argv)==4 and sys.argv[2]=='compute'
        print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2,allow_nan=False))

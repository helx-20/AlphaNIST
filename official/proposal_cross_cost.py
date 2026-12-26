"""Actual use of paired copies. Split-source mix vs conditional means, using both weight orders."""
import numpy as np

STEPS=2*4096*32*4000
NAMES=['大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45']
GROUPS=('plain','sprint','fixedplain','fixedfork')


def summary(v,active):
    t=v['total']
    assert t['total_steps']==STEPS and t['replaced']==t['selected']
    assert len(v['by_task'])==5
    counts,steps=[],[]
    for b in v['by_task']:
        assert type(b['selected']) is int and type(b['steps']) is int
        n,d=b['selected'],b['steps']
        assert 0<=n<=d<=350*n and (n>0)==active
        counts.append(n)
        steps.append(d)
    assert t['selected']==sum(counts) and t['steps']==sum(steps)
    return dict(copies=counts,steps=steps)


def contrast(a,b,parts=1):
    assert parts in (1,2)
    n=np.array([a['copies'],b['copies']],dtype=np.int64)
    s=np.array([a['steps'],b['steps']],dtype=np.int64)
    assert n.shape==s.shape==(2,5) and np.all(n>0) and np.all((s>=n)&(s<=350*n))
    z=n.sum(1)
    totals=s.sum(1)
    assert (totals<STEPS*parts).all()
    shares=n/z[:,None]
    mean=s/n
    observed=totals/z
    grid=shares@mean.T
    assert np.allclose(grid.diagonal(),observed,atol=1.e-11,rtol=0)
    mix=(shares[1]-shares[0])*mean.mean(0)
    within=(mean[1]-mean[0])*shares.mean(0)
    assert np.isclose((mix+within).sum(),observed[1]-observed[0],atol=1.e-11,rtol=0)
    number=(z[1]-z[0])*observed.mean()
    length=(observed[1]-observed[0])*z.mean()
    assert abs(float(number+length)-(totals[1]-totals[0]))<1.e-6
    return dict(copies=n.tolist(),by_task=s.tolist(),n=z.tolist(),cost=totals.tolist(),
                share=(totals/(parts*STEPS)).tolist(),mean=mean.tolist(),grid=grid.tolist(),
                mix=mix.tolist(),within=within.tolist(),number=float(number),length=float(length))


def extract(d,f,seed):
    assert d['seed']==f['first']==seed and seed in (74,76)
    assert d['limit']==40 and d['updates']==f['updates']==4000
    assert d['traffic']['tasks']==f['tasks']==NAMES
    v={k:d['traffic']['groups'][k] for k in GROUPS[:2]}
    v.update(f['arms'])
    assert tuple(v)==GROUPS and set(f['arms'])==set(GROUPS[2:])
    for k in GROUPS[:2]:
        assert v[k]['receipt']==d['receipts'][k]
    if seed==74:
        assert len({t['start'] for t in v.values()})==1
    else:
        assert len({t['start'] for t in v.values()})==4
    rows=[summary(v[k],i%2==1) for i,k in enumerate(GROUPS)]
    return contrast(rows[1],rows[3])


def aggregate(a,b):
    def merged(i):
        return {key:[x+y for x,y in zip(a[k][i],b[k][i],strict=True)]
                for key,k in (('copies','copies'),('steps','by_task'))}
    return contrast(merged(0),merged(1),2)

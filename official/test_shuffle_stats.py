"""Validate trace and bias identities against direct vector calculations."""
import itertools
import numpy as np
from shuffle_stats import ARMS,METRICS,PAIRS,analyze,evaluate,raw,resamples


def grams(x):
    return np.einsum('taid,tbjd->taibj',x,x)


def direct(x):
    y=x-x[:,:1]
    n=y.shape[2]
    var=x.var(axis=2,ddof=1).sum(-1).mean(0)
    bias=sum((y[:,:,i]*y[:,:,j]).sum(-1).mean(0) for i,j in itertools.permutations(range(n),2))/(n*(n-1))
    return var,bias


def main():
    rng=np.random.default_rng(75)
    n=11
    g=rng.normal(size=(2,3,n,7))
    a,b=rng.normal(size=(2,2,3,n,10))
    y=(a+b)*.5
    u=np.square(a-b).sum(-1)*.5
    s,s0=rng.uniform(.1,.7,size=(2,2,3,n))
    w=np.full((1,2,n),1./n)
    extra=np.stack([s,s0,u],axis=-1)
    ratios,stats,ok=evaluate(grams(g),grams(y),extra,w,True)
    assert ok.all()
    vg,bg=direct(g)
    vy,by=direct(y)
    avg=lambda z:z.mean(axis=(0,2))
    total=vy+avg(u)*.5
    expect=[vg+bg,vg+bg+avg(s),avg(s),avg(s0),total+by,avg(u),vy-.5*avg(u)]
    for ix,(key,val) in enumerate(zip(METRICS,expect,strict=True)):
        np.testing.assert_allclose(stats[key][0],val,atol=1.e-12)
        base=total[0] if ix>=5 else val[0]
        for r,(i,j) in enumerate(PAIRS):
            np.testing.assert_allclose(ratios[0,ix,r],(val[i]-val[j])/base,atol=1.e-12)
    np.testing.assert_allclose(stats['within']+stats['between'],stats['total'])
    np.testing.assert_allclose(stats['total'][0],(a.var(2,ddof=1)+b.var(2,ddof=1)).sum(-1).mean(0)/2+
                               ((a-b).mean(2)**2).sum(-1).mean(0)/4-
                               ((a-b).var(2,ddof=1)).sum(-1).mean(0)/4/n)
    w=resamples(7,2,n,82)
    v,c=raw(grams(g),w,False)
    for r,p in enumerate(w):
        d=np.stack([x[:,np.repeat(np.arange(n),np.rint(z*n).astype(int))] for x,z in zip(g,p)])
        np.testing.assert_allclose(v[r],d.var(axis=2).sum(-1).mean(0))
        np.testing.assert_allclose(c[r],((d-d[:,:1]).mean(2)**2).sum(-1).mean(0),atol=1.e-12)
    x=analyze(grams(g),grams(y),extra,400)
    assert x['valid'] and x['critical']>1.3 and x==analyze(grams(g),grams(y),extra,400)
    assert sum(map(len,x['estimates'].values()))==21
    # Perfectly equal arms imply zero-variance contrasts. No directional claims.
    z=analyze(grams(g),grams(y),np.ones_like(extra),40)
    assert not z['valid'] and not z['passes'] and z['flat']
    z=analyze(grams(0.*g),grams(y),extra,40)
    assert not z['valid'] and not z['denominator'] and z['valid_draws']==0
    # One repeated observation per stratum: no between-batch spread, negative conditional mean estimate retained.
    y=np.repeat(y[:,:,:1],n,axis=2)
    ratios,stats,_=evaluate(grams(g),grams(y),extra,w)
    assert (stats['between']<0).all()
    print('SHUFFLE_STATS_OK')


if __name__=='__main__':
    main()

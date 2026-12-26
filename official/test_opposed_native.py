"""Original-noise-only family check with duplicate lanes and asymmetric synthetic gaps."""
from copy import deepcopy
import numpy as np
from opposed_native import AGES,REF,ORDER,RESULTS,NEW,analyze,decide,FLOOR
LEVELS=('native',)


def direct(x,u,v):
    # Use differences formed before the time regression.
    d=np.stack([x[...,ORDER.index((u,NEW,a))]-x[...,ORDER.index((u,v,a))] for a in AGES],-1)
    return series(d)


def series(d):
    vals={str(a):d[...,a-73] for a in AGES}
    vals['mean']=d.mean(-1)
    vals['shift']=d[...,4:].mean(-1)-d[...,:4].mean(-1)
    vals['slope']=np.linalg.lstsq(np.stack([np.ones(8),np.arange(73,81)],-1),d.T,rcond=None)[0][1]
    return vals


def test():
    rng=np.random.default_rng(883)
    key=rng.integers(0,7,size=(5,5,17))
    z=rng.integers(0,3,size=key.shape+(24,))
    raw={k:{s:z[...,i]==j for j,s in enumerate(RESULTS)} for i,k in enumerate(ORDER)}
    points=(z==0).mean((0,1,2))*100.
    draw=np.zeros((100,24))
    rng=np.random.default_rng(7341)
    for s,y in zip(key.reshape(25,-1),z.reshape(25,17,24),strict=True):
        unique=np.unique(s)
        for j in range(len(draw)):
            p=rng.choice(unique,len(unique),replace=True)
            lanes=np.concatenate([y[s==a] for a in p])
            draw[j]+=(lanes==0).mean(0)*4.
    x=np.vstack([points,draw])
    prev={}
    expect={}
    for l in LEVELS:
        ds=np.stack([x[:,ORDER.index((l,'sprint',a))]-x[:,ORDER.index((l,'plain',a))] for a in AGES],-1)
        for k,v in series(ds).items():
            prev[f'sprint_plain_{k}']=dict(pp=v[0],se=np.std(v[1:],ddof=1))
        for m in REF:
            for k,v in direct(x,l,m).items():
                expect[f'{m}_{k}']=v
    assert len(prev)==11 and len(expect)==22
    for i in range(47-len(prev)):
        prev[str(i)]={}
    prior=dict(items=prev,family=47,seed=7341,draws=100)
    data=analyze(raw,key,prior,100)
    assert set(data['items'])==set(expect) and data['family']==22 and data['checked']==11
    z=np.stack(list(expect.values()),-1)
    sd=z[1:].std(0,ddof=1)
    q=np.sort(np.max(np.abs(z[1:]-z[0])/sd,axis=1))
    c=q[94]*.95+q[95]*.05
    np.testing.assert_allclose(c,data['max_z'],atol=1.e-10,rtol=0.)
    assert abs(FLOOR-3.2543894872943353)<1.e-11
    c=max(c,FLOOR)
    np.testing.assert_allclose(c,data['critical'],atol=1e-10,rtol=0)
    for i,k in enumerate(expect):
        row=data['items'][k]
        np.testing.assert_allclose([row['pp'],row['se'],*row['joint']],
            [z[0,i],sd[i],z[0,i]-c*sd[i],z[0,i]+c*sd[i]],atol=1.e-10,rtol=0)
    for bad in ('missing','overlap','ignore_prior','swapped'):
        alt=deepcopy(raw)
        ref=deepcopy(prior)
        if bad=='missing':
            del alt[ORDER[1]]
        if bad=='overlap':
            alt[ORDER[0]]['clean'].fill(True)
        if bad=='ignore_prior':
            ref['items']['sprint_plain_mean']['se']=1.e6
        if bad=='swapped':
            alt[ORDER[0]],alt[ORDER[1]]=alt[ORDER[1]],alt[ORDER[0]]
        try:
            analyze(alt,key,ref,100)
        except AssertionError:
            continue
        raise AssertionError(bad)
    vals={k:dict(joint=[1.,2.]) for k in expect}
    assert all(v['accelerating'] for v in decide(vals).values())
    vals['sprint_mean']['joint']=[0.,1.]
    assert not decide(vals)['sprint']['average'] and not decide(vals)['sprint']['accelerating']
    vals['plain_shift']['joint']=None
    assert decide(vals)['plain']['average'] and decide(vals)['plain']['accelerating'] is None
    print('Paired native: 22 tests, conservative normal guard, 11 controls and cluster reconstruction')


if __name__=='__main__':
    test()

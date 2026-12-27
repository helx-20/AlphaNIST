"""Independent slot enumeration for the two registered comparisons and negative input tests."""
import numpy as np
from matrix_five_stats import ORDER,NAMES,PAIRS,SEED,analyze,bootstrap
from matrix_panel import review,IDS,BASE,BUNDLE,FORK,AMPS,ORIGINAL
from copy import deepcopy


def test():
    z=np.random.default_rng(99).integers(0,3,(5,5,23,3))
    slots=np.broadcast_to(np.arange(23)**2%11,(5,5,23))
    y=z==0
    reps=200
    estimate=analyze(z,slots,reps)
    rng=np.random.default_rng(SEED)
    direct=np.zeros((reps,3))
    for i in range(5):
        for j in range(5):
            names=np.unique(slots[i,j])
            for index,which in enumerate(rng.choice(names,(reps,len(names)))):
                ix=np.concatenate([np.where(slots[i,j]==v)[0] for v in which])
                direct[index]+=4.*y[i,j,ix].mean(0)
    np.testing.assert_allclose(bootstrap(y,slots,reps),direct,atol=1.e-12)
    pivots=[]
    for k,(a,b) in zip(NAMES,PAIRS,strict=True):
        r=estimate['items'][k]
        d=y[...,a].mean()*100-y[...,b].mean()*100
        boot=direct[:,a]-direct[:,b]
        np.testing.assert_allclose([r['pp'],r['se']],[d,boot.std(ddof=1)],atol=1.e-10)
        pivots.append(abs(boot-d)/r['se'])
        assert r['net']==sum(r['by_bank'])==sum(r['by_task'])==r['gained']-r['lost']
        for j,m in enumerate(r['reference_to_variant']):
            for x in range(3):
                for q in range(3):
                    assert m[x][q]==int(((z[:,j,:,b]==x)&(z[:,j,:,a]==q)).sum())
    np.testing.assert_allclose(estimate['critical'],np.quantile(np.max(pivots,axis=0),.95),atol=1.e-10)
    z0=np.zeros_like(z)
    z0[...,0]=1
    z0[...,1]=np.arange(23)[None,None,:]%2
    z0[...,2]=np.arange(23)[None,None,:]%7==1
    assert analyze(z0,slots,reps)['passed']
    z0[...,0]=0
    assert not analyze(z0,slots,reps)['passed']
    dummy=analyze(np.zeros_like(z),slots,reps)
    assert not dummy['passed'] and dummy['critical'] is None
    sd=[1.]*8
    u=dict(task=np.repeat(IDS,512).tolist(),seed=8741,slots=list(range(2560)),length=[375]*2560)
    for tag,a in AMPS.items():
        v=dict(u,correction=dict(key=tag,alpha=a,sd=sd,source=BUNDLE,encoder=FORK,
                active=350*2560,saturated=1,sum=9.,limit=.25,peak=a*a/64.))
        assert review(v,u,tag,sd)['saturated']==1
        for field,wrong in [('key',ORIGINAL),('source',BASE),('sd',[.9]*8),('sum',.1),
                            ('alpha',0),('peak',.16),('active',375*2560),('limit',.3),('seed',8888)]:
            x=deepcopy(v)
            (x if field=='seed' else x['correction'])[field]=wrong
            try:
                review(x,u,tag,sd)
            except AssertionError:
                pass
            else:
                raise AssertionError(field)
    print('PASS direct slot draws, outcome transitions, simultaneous family, 18 invalid settings')


if __name__=='__main__':
    test()

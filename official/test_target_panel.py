"""Independent slot enumeration for the two registered comparisons and negative input tests."""
import numpy as np
from target_stats import ORDER,NAMES,PAIRS,SEED,analyze,bootstrap,attribution
from target_panel import review,IDS,BASE,BUNDLE,FORK,AMPS,ORIGINAL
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
    first=[0]*2560
    first[0]=17
    v=dict(u,correction=dict(key=ORDER[2],alpha=2,sd=sd,source=BUNDLE,encoder=FORK,
             active=350*2560,saturated=1,sum=9.,extra=.35,first=first,limit=.6,peak=.0625))
    assert review(v,u,sd).tolist()==first
    for field,wrong in [('key',ORIGINAL),('source',BASE),('sd',[.9]*8),('sum',.1),('alpha',3),
                        ('peak',.16),('active',375*2560),('limit',5.5),('seed',8888),('extra',7),
                        ('first',[351]*2560),('first',[16]*2560),('first',first[1:]),('saturated',0)]:
        x=deepcopy(v)
        (x if field=='seed' else x['correction'])[field]=wrong
        try:
            review(x,u,sd)
        except AssertionError:
            pass
        else:
            raise AssertionError(field)
    p=np.resize([0,17,32,33,64,65,128,129,350],slots.shape)
    g=attribution(z,p)
    assert [r['steps'] for r in g]==[[0,0],[1,32],[33,64],[65,128],[129,350]]
    for r in g:
        lo,hi=r['steps']
        use=(p>=lo)&(p<=hi)
        assert r['gained']==int(((~y[...,1])&y[...,2]&use).sum())
        assert r['lost']==int((y[...,1]&(~y[...,2])&use).sum())
    np.testing.assert_allclose(sum(r['pp'] for r in g),estimate['items']['goal_two']['pp'],atol=1.e-10)
    np.testing.assert_array_equal(sum(np.asarray(r['by_task']) for r in g),estimate['items']['goal_two']['by_task'])
    print('PASS exact slot enumeration, two simultaneous contrasts, five time ranges, 14 negative tests')


if __name__=='__main__':
    test()

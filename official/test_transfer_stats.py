"""Independent slot enumeration for the transfer contrasts and negative input tests."""
import numpy as np
from transfer_stats import ORDER,NAMES,SEED,analyze,bootstrap
from transfer_panel import review,IDS,BASE,BUNDLE,FORK,AMPS,ORIGINAL,compare_starts,previous,protocol
from copy import deepcopy


def test():
    z=np.random.default_rng(99).integers(0,3,(5,5,23,4))
    slots=np.broadcast_to(np.arange(23)**2%11,(5,5,23))
    y=z==0
    reps=200
    estimate=analyze(z,slots,reps)
    rng=np.random.default_rng(SEED)
    direct=np.zeros((reps,4))
    for i in range(5):
        for j in range(5):
            names=np.unique(slots[i,j])
            for index,which in enumerate(rng.choice(names,(reps,len(names)))):
                ix=np.concatenate([np.where(slots[i,j]==v)[0] for v in which])
                direct[index]+=4.*y[i,j,ix].mean(0)
    np.testing.assert_allclose(bootstrap(y,slots,reps),direct,atol=1.e-12)
    pivots=[]
    def pairs(x):
        a,b,c,d=x.T
        return [d-c,(d-b)-(c-a),d-b]
    for k,d,boot in zip(NAMES,pairs(y.mean((0,1,2))*100),pairs(direct),strict=True):
        r=estimate['items'][k]
        np.testing.assert_allclose([r['pp'],r['se']],[d,boot.std(ddof=1)],atol=1.e-10)
        pivots.append(abs(boot-d)/r['se'])
        assert r['net']==sum(r['by_bank'])==sum(r['by_task'])==-r['safety']-r['timeout']
        np.testing.assert_allclose(d*slots.size/100,r['net'])
    for h,(b,a) in enumerate([(0,1),(2,3)]):
        for j,m in enumerate(estimate['transitions'][h]['base_to_adjusted']):
            for x in range(3):
                for q in range(3):
                    assert m[x][q]==int(((z[:,j,:,b]==x)&(z[:,j,:,a]==q)).sum())
    np.testing.assert_allclose(estimate['critical'],np.quantile(np.max(pivots,axis=0),.95),atol=1.e-10)
    dummy=analyze(np.zeros_like(z),slots,reps)
    assert not dummy['passed'] and dummy['critical'] is None
    sd=[1.]*8
    u=dict(task=np.repeat(IDS,512).tolist(),seed=8741,slots=list(range(2560)),length=[375]*2560)
    for tag,a in AMPS.items():
        v=dict(u,correction=dict(key=tag,alpha=a,sd=sd,source=BUNDLE,encoder=FORK,
                active=350*2560,saturated=1,sum=9.,limit=.25,peak=a*a/64.))
        assert review(v,u,tag,sd)['saturated']==1
        for field,wrong in [('key',ORIGINAL),('source',BASE),('sd',[.9]*8),('sum',.1),
                            ('alpha',0),('peak',.1),('active',375*2560),('limit',.3),('seed',8888)]:
            x=deepcopy(v)
            (x if field=='seed' else x['correction'])[field]=wrong
            try:
                review(x,u,tag,sd)
            except AssertionError:
                pass
            else:
                raise AssertionError(field)
    first=dict(u,model='72',sha=previous.BASE,raw_over_09_10=5,outcome=[0]*2560)
    last=dict(first,model='84',sha=BASE,raw_over_09_10=3)
    compare_starts([first]*8,[last]*8)
    for field,value in [('model','72'),('sha',previous.BASE),('slots',[]),('seed',8742),('correction',{})]:
        try:
            compare_starts([first]*8,[last]*7+[dict(last,**{field:value})])
        except AssertionError:
            continue
        raise AssertionError(field)
    protocol()
    print('PASS transfer slots, reference transitions, drift of gain, exact pairing and negative controls')


if __name__=='__main__':
    test()

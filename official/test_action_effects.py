"""Reproduce the contrasts and the first stratified redraw without matrix multiplication."""
import numpy as np
from action_effects import analyze,decide,contrast,ORDER,NAMES,EFFECTS,draw_by_task,SEED
from action_full import native


def test():
    rng=np.random.default_rng(528)
    a=rng.random((6,8))
    x=contrast(a.ravel())
    assert native.NEW==tuple(dict.fromkeys(m for m,_ in ORDER))[2:]
    for j,(u,v) in enumerate([(5,1),(5,2),(4,2),(5,3),(5,4),(3,2),(5,3),(2,0),(2,1),(3,1),(4,1)]):
        y=a[u]-a[v]
        if j==6:
            y-=a[4]-a[2]
        d=EFFECTS[j]
        np.testing.assert_allclose([x[d+'_'+str(i)] for i in range(73,81)],y)
        np.testing.assert_allclose(x[d+'_mean'],y.mean())
        np.testing.assert_allclose(x[d+'_slope'],np.polyfit(np.arange(73,81),y,1)[0])
        np.testing.assert_allclose(x[d+'_shift'],y[4:].mean()-y[:4].mean())
    slots=np.broadcast_to(np.array([0,0,0,1,2,2,3,4]),(5,5,8))
    z=rng.integers(0,3,slots.shape+(48,))
    v=draw_by_task(z==0,slots,100)
    rep=np.zeros_like(v)
    ref=np.random.default_rng(8541)
    for k in range(5):
        for i in range(5):
            draws=ref.integers(0,5,size=(100,5))
            for j,q in enumerate(draws):
                hit=np.concatenate([z[k,i,slots[k,i]==l] for l in q])
                rep[i,j]+=20*(hit==0).mean(0)
    np.testing.assert_allclose(v,rep,rtol=0,atol=1.e-12)
    raw={k:{name:z[...,j]==m for m,name in enumerate(('clean','safety','timeout'))}
         for j,k in enumerate(ORDER)}
    r=analyze(raw,slots,None,100)
    assert r['family']==121 and r['seed']==8541==SEED
    x=contrast((z==0).mean((0,1,2))*100)
    y=contrast(rep.mean(0))
    test=np.array([y[k]-x[k] for k in NAMES])
    q=np.quantile(np.max(abs(test/test.std(1,ddof=1)[:,None]),0),.95)
    np.testing.assert_allclose(q,r['critical'])
    ok={k:{'joint':[.02,.03]} for k in NAMES}
    assert all(t['accelerating'] for t in decide(ok).values())
    ok['D_plain_slope']['joint']=[-.001,.2]
    assert not decide(ok)['D_plain']['accelerating'] and decide(ok)['D_plain']['average']
    ok['D_plain_mean']['joint']=None
    assert decide(ok)['D_plain']['accelerating'] is None
    print('ACTION_EFFECTS 121 estimands, independent stratified paired slot redraws and signs')


if __name__=='__main__':
    test()

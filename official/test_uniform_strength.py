"""Compare aggregated moments with direct episode replay at every proposed strength."""
import numpy as np
from uniform_strength import LEVELS,mix,block,scale,measure,anchor
from uniform_budget import moments,match,rates


def test():
    law=np.array([0.,.75,0.,.15,.10])
    u=np.ones(5)/5
    q=(u+law)/2
    p=np.array([.08,.15,.13,.21,.43])
    rng=np.random.default_rng(92)
    stages=[]
    for size in (50,91):
        slot=rng.integers(0,5,size)
        y=rng.integers(0,3,size)
        t=np.where(y==2,350,rng.integers(1,351,size))
        h=np.stack([np.bincount(v,minlength=5) for v in (slot,slot[y==1],slot[y==2])])
        cost=np.bincount(slot,weights=t,minlength=5)
        stages.append((slot,y,t,h,cost))
    for i in LEVELS:
        a=i/8
        d=mix(q,i)
        np.testing.assert_allclose(d,(1-a)*u+a*law,atol=1.e-15,rtol=0.)
        if i>0:
            assert np.array_equal(np.argsort(d,kind='stable'),np.argsort(law,kind='stable'))
        assert d[0]==d[2]
        sums=np.zeros(12)
        exact=np.zeros(12)
        refs=[]
        for ids,y,t,h,cost in stages:
            sums+=scale(block(p,d,h,cost),cost.sum())
            refs.append(match(moments(p,d,h,cost),cost.sum()))
            rel=d[ids]/u[ids]
            w=p[ids]/d[ids]
            base=rel*t.sum()/(rel@t)
            f,s,l=y!=0,y==1,y==2
            for j,v in enumerate((np.ones_like(y),s,l,t,f*w,f*w*w,t*w,t*w*w,s*w,s*w*w,l*w,l*w*w)):
                exact[j]+=base@v
        r=measure(sums,float((p/d).max()))
        anchor(r,rates(sum(refs)))
        np.testing.assert_allclose(r['totals'],exact,rtol=1.e-12)
        for j,k in enumerate((4,8,10)):
            np.testing.assert_allclose(r['ess_per_10k'][j],10000*exact[k]**2/(exact[k+1]*exact[3]),rtol=1.e-12)
    assert np.array_equal(mix(q,4),q)
    np.testing.assert_array_equal(mix(q,0),u)
    h=np.array([[2]*5,[0]*5,[0]*5])
    v=measure(block(p,u,h,np.full(5,36)),float(max(p/u)))
    assert v['ess_per_10k']==[0.]*3
    for dist,i in ((q,7),(q,-1),(q,.5),(law,1),(2*q,1)):
        try:
            mix(dist,i)
        except AssertionError:
            continue
        raise AssertionError('invalid archived table or level accepted')


if __name__=='__main__':
    test()
    print('UNIFORM_STRENGTH_OK')

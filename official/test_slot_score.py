"""Changing the sampling law changes both terms and the baseline in each bootstrap draw."""
import numpy as np
from slot_score import ORDER,compare,evaluate,inference,resample


def run():
    q=np.array([.25,.75])
    n=288
    rng=np.random.default_rng(779)
    k=n*4
    i=np.tile([0,1,1,1],n)
    u=np.full(2,.5)
    a=np.array([.4,.6])
    b=np.array([.7,.3])
    t=rng.uniform(2.,20.,k)
    y=rng.uniform(1.,9.,(k,2))
    v=y/(2*q[i,None])**2
    data=dict(slot=i,steps=t,values=v,block=np.repeat(np.arange(n),4))
    x,d=evaluate(data,q,dict(zip(ORDER,[a,b,u,q],strict=True)))
    np.testing.assert_allclose(x[:,0],4.)
    np.testing.assert_allclose(d['uniform']['mass'],1.)
    for name,z in zip(ORDER,(a,b,u,q),strict=True):
        mean_t=sum(z[j]*t[i==j].mean() for j in [0,1])
        mean_v=sum(y[i==j].mean(0)/(4*z[j]) for j in [0,1])
        np.testing.assert_allclose(d[name]['cost'],mean_t*mean_v)
    g={'review':x,'holdout':x.copy()}
    h=inference(g,reps=240,seed=77)
    assert h['valid'] and h['family']==12
    r=np.random.default_rng(77)
    for k in g:
        p=resample(g[k],r,240)
        sd=(p[:,1]*p[:,2]/(p[:,10]*p[:,11])).std(ddof=1)
        np.testing.assert_allclose(h['rows'][k]['original']['raw']['sd'],sd)
    x[:,1:4]=x[:,4:7]
    assert not inference(g,reps=30)['valid']
    g['holdout']=x.copy()
    d=inference(g,same=True,reps=30)
    assert d['valid'] and not d['improved'] and d['family']==8
    assert d['rows']['review']['deciles']['adam']['joint']==[0.,0.]
    x[:,5]=-1.
    assert not compare(x)[1].any()
    assert not inference(g,reps=30)['valid']
    print('independent baseline denominators, moments, exact equality, invalid draws passed')


if __name__=='__main__':
    run()

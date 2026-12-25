"""Positive and signed labels, KKT floor, pooled folds, chronology and deterministic selection."""
import numpy as np
from slot_fit import predict,moments,tree,fit,choose,MIX,blend,evaluate


def run():
    r=np.random.default_rng(80251)
    n=128
    k=288*8
    x=r.normal(size=(n,4)).astype(np.float32)
    q=.5/n+r.uniform(.75,1.25,size=n)/(2*n)
    q/=q.sum()
    i=r.choice(n,p=q,size=k)
    y=np.where(x[i,0]>0.,22.,4.)
    z=dict(slot=i,steps=2+y,values=np.column_stack([2*y+1.,y]),block=np.repeat(np.arange(288),8))
    a,t,v=moments(q,z)
    np.testing.assert_allclose(v/(n*q[i])**2,2*y+1.)
    p,info=predict(x,i,np.zeros(k))
    assert info==dict(mean=0.,iterations=0) and not p.any()
    alt=z['values'].copy()
    alt[0,0]=-1.
    law,info=tree(x,q,dict(z,values=alt))
    assert law.min()>=.5/n and abs(law.sum()-1)<1.e-11 and info['observation']==1
    assert info['negative']['iterations']==100 and info['positive']['iterations']==100
    s=np.ones((3,len(MIX),3))
    assert choose(s)[0]==0.
    s[:,1,2]=[.1,1.,1.]
    s[:,2,1]=[.11,.11,20.]
    assert choose(s)[0]==.25
    b=blend(q,law,.5)
    np.testing.assert_array_equal(b,(q+law)/2.)
    u=evaluate(z,q,q,law)
    np.testing.assert_allclose(u[0],[k,t.sum(),z['values'][:,0].sum()])
    h,d=fit(x,q,z)
    assert h.min()>=.5/n and abs(h.sum()-1)<1.e-11
    assert d['combination']==MIX[np.argmin(d['cost'])]
    assert all(t['valid']==k//3 and t['train']==k*2//3 for t in d['folds'])
    assert all(t['length']['iterations']==100 for t in d['folds'])
    change=z['values'].copy()
    change[z['block']<96,:]*=2.
    _,changed=fit(x,q,dict(z,values=change))
    assert changed['folds'][0]==d['folds'][0] and changed['folds'][1]!=d['folds'][1]
    print('tree, sign decomposition, chronological exclusion, blend and population law OK')


if __name__=='__main__':
    run()

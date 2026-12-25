"""Test censoring at the edge, symmetry and invariance to all decisions downstream."""
import numpy as np
from stop_policy import features,fit,execute,release,ridge,FULL


def run():
    rng=np.random.default_rng(451)
    n=9000
    off=rng.choice([8,16,24,32],n)
    x=features(rng.uniform(.3,1.8,n),rng.integers(8,80,n),off,
               rng.uniform(4000,15000,n),rng.uniform(10,60,n))
    dt=rng.integers(1,145,(n,2))
    live=(dt[:,None,:]>off[:,None,None]+np.arange(3)[None,:,None]*32)
    a=live.sum(2)
    s=np.maximum(0.,dt[:,None,:]-off[:,None,None]-np.arange(3)[None,:,None]*32).mean(2)
    r=80*s+(x[:,:1]-x[:,:1].mean())*np.array([300.,-120.,180.])
    r[a==0]=0.
    model=fit(x,a,s,r,80.)
    y,history=execute(model,x,a)
    assert history[0,0]==n and np.array_equal(history[:,0],history[:,1:4].sum(1))
    assert np.array_equal(history[1:,0],history[:-1,3])
    assert np.array_equal(history[:,4:].sum(1),history[:,2])
    assert history[:,1].sum()+history[-1,3]==(y==FULL).sum()
    sides=rng.integers(0,2,n)
    for flag in [sides,1-sides]:
        # Expose the count alone. Swapping the retained route cannot alter a decision.
        permuted=np.where(flag[:,None,None]==0,live,live[:,:,::-1])
        out,events=execute(model,x,permuted.sum(2))
        assert np.array_equal(y,out) and np.array_equal(events,history)
    for k in (0,1):
        masked=a.copy()
        masked[:,k+1:]=0
        out,h=execute(model,x,masked)
        assert np.array_equal(y<=k,out<=k) and np.array_equal(h[:k+1],history[:k+1])
    assert np.all((y==FULL)|a[np.arange(n),np.minimum(y,2)].astype(bool))
    xx=np.ones((64,6))
    assert ridge(xx[:63],np.ones(63))=={'n':63}
    c=ridge(xx,np.zeros(64))
    assert not release({'1':c,'2':c},xx,np.ones(64,int)).any()
    for k in [1.,-1.]:
        m=ridge(xx,k*np.ones(64))
        test=release({'1':m,'2':m},xx,np.ones(64,int))
        assert (test==(k>0)).all()
    print('Postponement, exact terminal boundary, symmetric retention, censored future and small leaves OK')


if __name__=='__main__':
    run()

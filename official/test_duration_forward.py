"""Check the eligibility frontier, legacy q at reset, band ties and per-step moments."""
import numpy as np
from duration_forward import advance,candidates,prior,report,totals,window


def test():
    # Unordered lanes within a tick. The last birth is intentionally censored.
    ticks=np.array([0,50,171,172,512,513,673,674,675,850,850,1200])
    cols=np.array([1,0,1,0,1,0,1,0,1,0,1,0])
    y=np.array([1,2,0,1,2,0,1,1,1,1,2,0])
    length=np.where(y==2,350,7)
    data=[dict(when=ticks,slots=cols,y=y,length=length)]
    n=2
    edges=[512,1024]
    tables=np.array([[.6,.4],[.25,.75],[.5,.5]])
    h=np.zeros((6,n))
    h,num=advance(h,data,edges,tables,0,512,512)
    assert num==2
    np.testing.assert_allclose(h[0],[1,1])
    h,num=advance(h,data,edges,tables,512,1024,512)
    assert num==6
    expected=np.zeros_like(h)
    for t,k,r,l in zip(ticks,cols,y,length,strict=True):
        if t>674:
            continue
        inv=1/(2*tables[int(t>512),k])
        expected[:,k]+=np.array([1,r>0,inv,inv*(r>0),l,l*inv])*(.5 if t<=162 else 1.)
    np.testing.assert_allclose(h,expected)
    data[0]['y'][ticks>674]=2
    data[0]['length'][ticks>674]=350
    h0,_=advance(np.zeros_like(h),data,edges,tables,0,512,512)
    h1,_=advance(h0,data,edges,tables,512,1024,512)
    np.testing.assert_array_equal(h1,h)
    np.testing.assert_array_equal(window(data,171,513,2),[[2,2],[1,0],[0,1],[14,357]])
    # One prior band. Both halves have the same failure risk but different durations.
    k=64
    u=np.full(k,1./k)
    obs=np.ones(k)*12
    fail=np.ones(k)*2
    time=obs*np.repeat([30.,120.],k//2)
    sample=np.stack((obs,fail,obs,fail,time,time))
    f,t=prior(u,sample)
    np.testing.assert_allclose(f,np.full(k,1/6))
    np.testing.assert_allclose(t,(time+8*75.)/20.)
    z=candidates(u,u,sample)
    np.testing.assert_allclose(z['updated'],u)
    assert min(z['duration'][:32])>max(z['duration'][32:])>=.5/k
    first=candidates(u,u,np.zeros_like(sample))
    assert all(np.array_equal(v,u) for v in first.values())
    sample[:,-1]=0
    f,t=prior(u,sample)
    np.testing.assert_allclose(t[-1],time[:-1].sum()/obs[:-1].sum())
    rng=np.random.default_rng(248)
    for n in (32,96,157):
        target,observed,q=rng.dirichlet(np.ones(n),size=3)
        slot=rng.integers(n,size=2000)
        length=rng.integers(1,351,size=len(slot))
        y=rng.integers(0,3,size=len(slot))
        length[y==2]=350
        h=window([dict(when=np.arange(len(slot)),slots=slot,length=length,y=y)],0,len(slot)-1,n)
        a=totals(h,target,observed,q)
        w=target[slot]/q[slot]
        v=q[slot]/observed[slot]
        v*=length.sum()/(length@v)
        truth=np.array([[(v*w**i)@g for g in [y>0,y==1,y==2,np.ones(len(slot)),length]] for i in range(3)])
        np.testing.assert_allclose(a,truth)
        d=report(a)
        np.testing.assert_allclose(d['effective_per_10k'],truth[1,:3]**2/truth[2,:3]*1.e4/length.sum())
        h[1:3]=0
        assert report(totals(h,target,observed,q))['effective_per_10k']==[0.,0.,0.]


if __name__=='__main__':
    test()
    print('Causal update boundaries, duration and three outcome columns passed')

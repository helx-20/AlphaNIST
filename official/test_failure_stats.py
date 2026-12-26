"""Reconstruct the three binary arms by enumerating every split and its retained path."""
import numpy as np
from failure_stats import *
from failure_bits import binary as pair,incidence


def fixture(n=30,seed=2003):
    rng=np.random.default_rng(seed)
    a=rng.uniform(.5,2.,(n,3,13))
    a[:,:,0]=rng.integers([380,10,4],[501,21,10],size=(n,3))
    a[:,:,1]=a[:,:,0]*rng.uniform(30,120,(n,3))
    a[:,:,2]=a[:,:,0]*rng.uniform(.75,1.,(n,3))
    a[:,:,3]=a[:,:,1]*rng.uniform(.75,1.,(n,3))
    a[:,:,4]=a[:,:,2]*rng.uniform(1.1,1.4,(n,3))
    a[:,:,5:]=rng.uniform(.8,1.5,(n,3,8))*a[:,:,0,None]*10
    p=a[:,:,[0,1,2,4]]*10
    g=rng.uniform(0,1,(n,9))
    g[:,0]=rng.uniform(9000,14000,n)
    g[:,2]=rng.uniform(9000,14000,n)
    g[:,1]=(g[:,4]+g[:,5])/4
    g[:,3]=(g[:,4]+g[:,5]+2*g[:,6])/8
    u=np.stack([a[:,:,1].sum(1),a[:,:,0].sum(1),a[:,1:,0].sum(1),a[:,1:,4].sum(1)],1)*rng.uniform(.9,1.1,(n,4))
    m=rng.uniform(10,100,(n,14))
    m[:,:4]=a[:,:,[0,1,11,12]].sum(1)
    m[:,4]=p[:,:,0].sum(1)
    m[:,[5,8]]=g[:,[0,2]]
    h=rng.uniform(5,20,(n,5))
    h[:,[0,3]]=u[:,:2]
    h[:,1:3]=m[:,2:4]*rng.uniform(.85,1.1,(n,2))
    x=np.column_stack([a.reshape(n,-1),p.reshape(n,-1),g,u,m,h])
    return x


def exact():
    y=np.array([[0,0,1],[0,1,1],[1,1,1],[1,0,2],[2,0,0],[0,0,0]])
    w=np.array([.4,.8,.7,1.15,1.6,.6])
    fail=(y>0).astype(float)
    steps=np.full_like(y,13)
    g=np.r_[pair(y,steps,w),incidence(y)]
    # Here we check each pair against its own random single-path baseline.
    for col,pairs in [(1,[(0,2),(1,2)]),(2,[(0,1)])]:
        signals=np.stack([w*fail[:,i] for ij in pairs for i in ij])
        x=signals.reshape(len(pairs),2,-1).mean(1)
        count=len(y)
        base=np.zeros((3,4))
        r=(signals>0).mean(0).sum()
        base[:,0]=[count-r,r,0]
        base[:,1]=13*base[:,0]
        base[1,2]=signals.mean(0).sum()
        base[1,3]=(signals**2).mean(0).sum()
        stats=binary(base[None],g[None],np.array([count]))
        truth=dict(c=26,positive=(x>0).mean(),square=(x**2).mean(),conditional_mean=x[x>0].mean(),
                   failure=26*(x**2).mean(),variance=26*x.var(),
                   ess_fraction=x[x>0].mean()**2/(x[x>0]**2).mean(),
                   ess_rate=10000*x.mean()**2/(26*(x**2).mean()))
        for k,v in truth.items():
            np.testing.assert_allclose(stats[k][0,col],v)
    print('Positive roots, total squared weight, means and costs match full enumeration')


def check():
    exact()
    a,b=fixture(),fixture(seed=775)
    u,v,t=values(a)
    assert t.shape==(30,4,4)
    aa,pp,gg,uu,mm,hh=split(a)
    np.testing.assert_allclose(u,aa[:,0,9:13]/aa[:,:,9:13].sum(1))
    np.testing.assert_allclose(t[:,0,0],uu[:,0]*uu[:,3]/mm[:,0]**2)
    np.testing.assert_allclose(t[:,0,2:],hh[:,:1]*hh[:,1:3]/mm[:,:1]**2)
    np.testing.assert_allclose(t[:,1,2:],mm[:,1:2]*mm[:,2:4]/mm[:,:1]**2)
    for i,h in [(2,8),(3,5)]:
        d=mm[:,h:h+1]/mm[:,4:5]
        gain=mm[:,h+1:h+3]/mm[:,4:5]
        np.testing.assert_allclose(t[:,i,2:],(mm[:,1:2]/mm[:,:1]+d)*(mm[:,2:4]/mm[:,:1]-gain))
    np.testing.assert_allclose(v[:,1]+v[:,3],v[:,2],atol=1.e-12)
    np.testing.assert_allclose(v[:,0]+v[:,2],v[:,4],atol=1.e-12)
    for k,r in zip(values(a*6),values(a),strict=True):
        np.testing.assert_allclose(k,r,atol=1.e-13)
    z=inference(a,b,size=10,reps=530)
    assert z==inference(a,b,size=10,reps=530)
    assert len(names()[0])==8 and len(names()[1])==40 and len(names()[2])==12
    ts=values(b.sum(0,keepdims=True))[2]
    tt=values(a.sum(0,keepdims=True))[2]
    assert abs(z['across']['rows']['I:failure']['value']-(ts[0,2,0]/tt[0,2,0]-1.))<1.e-12
    try:inference(a,a,size=9,reps=530)
    except AssertionError:pass
    else:raise AssertionError('invalid partition')
    print('Verified 8 + 40 + 12 simultaneous contrasts, independent draws and within-arm identities')


if __name__=='__main__':
    check()

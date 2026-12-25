"""Finite-support change-of-measure checks and two independent paired data families."""
import numpy as np
from ten_reference import project,values,summarize,interval,WIDTH,SOURCES,LAWS,EXTRA


def support():
    rng=np.random.default_rng(936)
    counts=np.array([8,2,13,17,5])
    q=counts/counts.sum()
    p=np.array([.1,.17,.21,.19,.33])
    slots=np.repeat(np.arange(5),counts)
    r=np.array([.2,.1,.28,.18,.24])
    f=np.full(5,.2)
    t=np.array([5.,8.,99.,45.,74.])
    g=rng.uniform(1.,10.,(5,2))*p[:,None]**2
    h=rng.uniform(.1,8.,(5,2))*p[:,None]**2
    a,b=project(t[slots],(g/q[:,None]**2)[slots],(h/q[:,None]**2)[slots],(r/q)[slots],(f/q)[slots])
    assert b.shape==(2,2)
    for i,l in enumerate([r,f]):
        row=a.reshape(2,7)[i]/len(slots)
        np.testing.assert_allclose(row[:6],np.r_[t@l,(g/l[:,None]).sum(0),(h/l[:,None]).sum(0),1.])
        np.testing.assert_allclose(row[-1],np.sum(l*l/q))
    check,_=project(t,g,None,np.ones_like(t),np.ones_like(t))
    np.testing.assert_allclose(check[:3],np.r_[t.sum(),g.sum(0)])


def datum(src,rng):
    n=int(rng.integers(12,35))
    k=n*8
    t=rng.integers(10,128,n)
    s=rng.uniform(.1,2.,(n,2,3,6))
    s[:,:,2]*=.25
    f=rng.uniform(-.05,.05,(k//2,2,3,6))
    u=rng.uniform(.3,1.7,(2,n))
    v0=np.sum(s[:,:,0]**2,axis=2)
    v1=np.sum((s[:,:,0]-s[:,:,2])**2,axis=2)
    base=np.r_[n,t.sum(),v0.sum(0),u[1]@t,(v0/u[1,:,None]).sum(0),k]
    A=t.mean()*v0.mean(0)
    add,_=project(t,v0,v1 if src=='control' else None,*u)
    if src=='boundary':
        cost=rng.uniform(.1,.6)
        row=np.r_[base,k,k*.1,k*.2,n*cost,n*.02,n*.06,np.zeros(3),1.1*k,k*.2,k*.3,np.zeros(3),add]
        B=(t.mean()+1.)*(v0.mean(0)-np.array([.1,.2]))
        E=(t.mean()-cost+1.1)*(v0.mean(0)+[.02,.06]-np.array([.2,.3]))
    else:
        def gram(z):
            return np.einsum('nijk,nilk->ijl',z,z).ravel()
        row=np.r_[base,gram(s),2*k,gram(f),np.ones(4),add]
        a0=np.sum(f[:,:,0]**2,axis=(0,2))/k
        a1=np.sum((f[:,:,0]-f[:,:,2])**2,axis=(0,2))/k
        N1=(t.mean()+2.)*(v0.mean(0)-a0)
        B0=t.mean()*v1.mean(0)
        B1=(t.mean()+2.)*(v1.mean(0)-a1)
    target=[]
    for ratio in u:
        X=(ratio*t).mean()*(v0/ratio[:,None]).mean(0)
        Y=(ratio*t).mean()*(v1/ratio[:,None]).mean(0)
        if src=='boundary':
            target.append([A/X-1.,B/X-1.,E/X-1.])
        else:
            target.append([A/X-1.,N1/X-1.,B0/X-1.,B1/X-1.,Y/X-1.,B0/Y-1.,B1/Y-1.,
                           (B0/X-A/X)-(Y/X-1.)])
    return row,np.asarray(target)


def fixture():
    rng=np.random.default_rng(32412)
    data={}
    for src in SOURCES:
        x,y=zip(*(datum(src,rng) for _ in range(192)))
        data[src]=a=np.stack(x)
        np.testing.assert_allclose(values(src,a)[0],np.stack(y),atol=1.e-12,rtol=1.e-11)
    return data


def test():
    support()
    x=fixture()
    out,r=summarize(x)
    assert len(r['tests'])==22 and r['family']==r['defined']==44 and r['critical']>0.
    assert summarize({k:z[:4] for k,z in x.items()},False)[1] is None
    for src in SOURCES:
        a=x[src].copy()
        assert a.shape==(192,WIDTH[src]+2*EXTRA[src])
        assert out[src]['reference']==int(a[:,0].sum())
        assert out[src]['births']==int(a[:,7].sum())
        for k in (0,4,7,WIDTH[src]+EXTRA[src]):
            q=a.copy()
            q[2,k]=0.
            try:
                values(src,q)
            except AssertionError:
                continue
            raise AssertionError((src,k))
        for law in LAWS:
            assert 0<out[src]['transport'][law]['ess']<=out[src]['reference']
    for p,v in [((-.2,.01),'lower'),((.2,-.01),'higher'),((.2,-.4),'unresolved')]:
        assert interval(p,[.03,.03],2.)['state']==v
    assert interval([0.,1.],[0.,.01],2.)['state']=='undefined'


if __name__=='__main__':
    test()
    print('Exact transport, two measures, independent cohorts, all 44 joint signs and invalid denominators verified')

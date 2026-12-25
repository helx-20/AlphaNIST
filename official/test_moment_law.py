"""Check the floor-constrained optimum and the two opposite likelihood-ratio powers."""
import numpy as np
from moment_law import solve,strata,table,propose,inventory
from moment_stats import components,pack,analyze,estimates


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise RuntimeError('accepted invalid input')


def objective(x,a,b):
    return (x@a)*((1./x)@b)


def main():
    rng=np.random.default_rng(781)
    for i in [1,2,3,6,10]:
        for _ in range(24):
            a,b=np.exp(rng.normal(0,2,size=(2,i)))
            l=rng.dirichlet(np.ones(i))*.5
            x,h=solve(a,b,l)
            y=rng.dirichlet(np.ones(i),size=600)*.5+l
            assert objective(y,a,b).min()>=h['objective']*(1.-1.e-10)
            ref=np.sqrt(b/a)
            ref/=ref.sum()
            if (ref>=l).all():
                np.testing.assert_allclose(x,ref)
            elif i==2:
                np.testing.assert_allclose(x[0],np.clip(ref[0],l[0],1-l[1]))
            other,_=solve(a*19,b*.001,l)
            np.testing.assert_allclose(x,other,rtol=1.e-9)
    reject(solve,[1.,2.],[-1.,2.],[.1,.2])
    reject(solve,[1.,2.],[0.,2.],[.1,.2])
    reject(solve,[1.,2.],[1.,2.],[.5,.5])
    q=np.array([.1,.1,.1,.1,.6])
    idx,n,m=strata(q)
    assert list(idx)==[0,0,0,0,1] and list(n)==[4,1]
    np.testing.assert_allclose(table(q,idx,n,np.array([.6,.4]),True),[.15]*4+[.4])
    np.testing.assert_allclose(table(q,idx,n,m,True),q)
    reject(table,q,idx,n,np.array([.39,.61]),True)
    # Exact q, records proportional to the slot mass. The current stored second moment
    # already contains p^2/q^2. Reweighting must recover the new expectation.
    q=np.array([.05,.05,.06,.07,.08,.09,.10,.12,.14,.24])
    p=np.full(10,.1)
    d=np.arange(1.,11.)
    v=rng.lognormal(0,2,size=10)
    slots=np.repeat(np.arange(10),np.rint(q*100).astype(int))
    score=(v*(p/q)**2)[slots]
    idx,x,fit=propose(q,slots,d[slots],score)
    assert x.shape==(10,5)
    inventory(x,p,np.arange(10)%5)
    z=dict(slot=slots,steps=d[slots],values=np.column_stack((score,3*score)),block=np.arange(100)%12)
    arr,_=components(z,x)
    rows=pack(z,x,12)
    np.testing.assert_allclose(rows[:,0].sum(),100)
    np.testing.assert_allclose(rows[:,1:].sum(0).reshape(5,3),arr.sum(0))
    for j,new in enumerate(x.T):
        a=new@d
        b=(p**2/new)@v
        np.testing.assert_allclose(arr[:,j].mean(0),[a,b,3*b],rtol=1.e-12)
        if j==3:
            assert np.isclose(a*b,fit['solution']['objective'])
    # Constant proposals make paired comparisons degenerate.
    reject(analyze,rows)
    const=np.ones((288,16))
    assert not analyze(const,200)['valid']
    calib=rng.lognormal(0,.1,size=(288,16))
    calib[:,0]=100
    ok=analyze(calib,500)
    assert ok['valid'] and len(ok['differences'])==6
    y=calib.copy()
    y[:,0]=0
    assert not analyze(y,200)['valid']
    zero=np.zeros(16)
    y[:]=calib
    y[:3]=zero
    assert analyze(y,200)['valid']
    np.testing.assert_allclose(estimates(calib.sum(0,keepdims=True))[2],
                               estimates(calib.sum(0,keepdims=True)*3)[2])
    print('moment KKT, direct enumeration, transport, zero blocks and denominator checks passed')


if __name__=='__main__':
    main()

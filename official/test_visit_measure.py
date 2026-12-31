"""Check derivatives against exact two-card sums after perturbing one start."""
import numpy as np
from visit_measure import (measure,predict_all,features,panel,simultaneous,
                           summarize_force,PAIRS)


def bruteforce(t,s,r,y,n,w):
    p=np.zeros(len(w))
    q=np.zeros(len(w))
    for j in range(5):
        k=t==j
        p[k]=.2*w[k]/sum(w[k])
        q[k]=p[k]/2+.1*(s[k]*w[k])/sum(s[k]*w[k])
    f=(y>0).astype(float)
    e=p/q
    assert np.max(e)<=2
    mu=np.mean(f@p)
    v=np.mean(((f*e-mu)**2)@q)
    draw=np.mean(f@q)
    cost=np.mean(n@q)
    loss=-np.mean((f*np.log(r)+(1-f)*np.log1p(-r))@p)
    return np.array([1.e4*draw,1.e6*draw/cost,cost*v,loss])


def main():
    rng=np.random.default_rng(35157)
    n=np.array([2,12,1,1,9])
    z=np.zeros(n.sum())
    z[[1,2,9,10,14,15]]=[5.,20.,49.,50.,50.01,12.]
    cols=np.expm1(summarize_force(z,n))
    np.testing.assert_allclose(cols,[[5,5,0,0],[50,49,3,2],[50.01,50.01,1,1],[12,12,1,0],[0]*4])
    n=500
    t=np.arange(n)%5
    s=rng.uniform(.001,.5,n)
    u=rng.integers(0,3,(2,n))
    y=np.where(rng.random((2,n))<.3,u,0)
    length=np.where(y==2,350,rng.integers(1,351,(2,n)))
    r=rng.uniform(.001,.6,n)
    w=np.ones(n)
    stat,influence,z=measure(t,s,r,y,length)
    np.testing.assert_allclose(stat,bruteforce(t,s,r,y,length,w))
    eps=1.e-4
    for k in rng.permutation(n)[:100]:
        a=w.copy()
        b=w.copy()
        a[k]+=eps
        b[k]-=eps
        delta=(bruteforce(t,s,r,y,length,a)-bruteforce(t,s,r,y,length,b))/(2*eps)
        np.testing.assert_allclose(delta,influence[k],rtol=2.e-6,atol=3.e-8)
    x=features(s,y[0],length[0],rng.random((n,4)),rng.random((n,6)))
    assert x['D'].shape==(500,14)
    use=np.arange(n)<300
    m,v,scores=predict_all(x,t,s,use,y,length)
    # Predictions and proposals cannot depend on later outcomes.
    Y=y.copy()
    Y[:,~use]=1
    N=length.copy()
    N[:,~use]=150
    m2,v2,s2=predict_all(x,t,s,use,Y,N)
    assert all(np.array_equal(q,v2[k]) for k,q in v.items())
    assert all(np.array_equal(q,s2[k]) for k,q in scores.items())
    tab=panel(t,v,scores,y,length)
    a=simultaneous([tab]*3,300)
    for p in PAIRS:
        assert a['tests']['mean_'+p+'_variance']['se']>0
        np.testing.assert_allclose(a['tests']['108_'+p+'_variance']['se'],a['tests']['mean_'+p+'_variance']['se'])
    # Shifting signs independently per segment would fail the preceding equality.
    y[0,8]=-1
    v=panel(t,v,scores,y,length)
    assert not v[1][8].any() and v[2]['n']==n-1
    print('OK 400 paired derivatives, prefix bounds, held-out isolation, 80 simultaneous contrasts')


if __name__=='__main__':
    main()

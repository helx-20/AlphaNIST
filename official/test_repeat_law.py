import numpy as np
from repeat_law import history,moments,design,proposal,law,choose,GRID


def tests():
    rng=np.random.default_rng(112722)
    labels=np.repeat(np.arange(5),np.arange(4,9))
    n=len(labels)
    p=.2/(4+labels)
    q=.5/n+.5*rng.dirichlet(np.ones(n))
    parts=[]
    for _ in range(3):
        i=rng.integers(0,n-4,53)
        t=rng.integers(1,351,53)
        raw=rng.normal(size=(53,2))
        v=raw*(p[i]/q[i])[:,None]**2
        np.testing.assert_allclose(moments(i,v,q),raw*(n*p[i])[:,None]**2)
        parts.append((i,t,v,i))
    x,y=history(parts,q)
    data=design(p,q,np.zeros((n,590)),(x,y))
    assert not data[-4:,-9:].any()
    assert np.all(data[:,:5].sum(1)==1.)
    for a in range(n):
        t,j=[],[]
        for i,u,v,_ in parts:
            t.extend(u[i==a])
            j.extend(v[i==a]*(q[a]*n)**2)
        if not t:
            assert not y[a].any() and not x[a].any()
            continue
        np.testing.assert_allclose(x[a],[len(t),np.mean(t),np.std(t)],atol=1e-10)
        z=[]
        for b in np.array(j).T:
            z.extend([b.mean(),b.max(),np.sqrt(b.clip(0)).mean()])
        np.testing.assert_allclose(y[a],z)
    for _ in range(120):
        a=np.exp(rng.normal(size=n)*5)
        w=proposal(a)
        assert np.min(w)>=.5/n
        assert np.sum(a/w)<=np.sum(a/q)+1.e-10
        v,check=choose(q,w,parts[-1],q)
        i,t,b,_=parts[-1]
        objective=[np.mean([j*q[s]/((1-m)*q[s]+m*w[s]) for j,s in zip(b[:,0],i,strict=True)]) for m in GRID]
        np.testing.assert_allclose(objective,check['objective'],atol=1.e-11)
        assert check['alpha']==GRID[int(np.argmin(objective))]
        np.testing.assert_allclose(v*(p/v),p)
    for invalid in (np.ones(5),np.array([0.,1.]),np.array([np.nan,1.])):
        try:
            law(invalid)
        except AssertionError:
            continue
        raise AssertionError('bad distribution')
    print('30 slots, 120 allocations, historical and held-out moments OK')


if __name__=='__main__':
    tests()

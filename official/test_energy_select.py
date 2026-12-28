"""Enumerate shuffle outcomes, then exercise the pre-shuffle exchange rule."""
from itertools import combinations
import numpy as np
from energy_select import scatter,control,terms,choose


def enumerated(x,start):
    y=x[start].reshape(-1,x.shape[-1])
    target=x.mean((0,1))
    n=len(y)
    permutations=np.array(list(combinations(range(n),n//4)))
    q=y[permutations].mean(1)
    dist=lambda a:np.square(a).sum(-1).mean()
    np.testing.assert_allclose(scatter(np.square(y).sum(),np.square(y.mean(0)).sum(),n),dist(q-y.mean(0)))
    v,a,p=terms(x.mean(1),np.square(x).sum((1,2)),x.shape[1])
    d=v[start].sum(0)
    np.testing.assert_allclose((a*(d@d)+p[start].sum())/len(start)**2,dist(q-target))
    return dist(q-y.mean(0)),dist(y.mean(0)-target)


def main():
    g=np.random.default_rng(140001)
    for t in (1,2,3,4,6,12):
        n=12//t
        x=g.normal(size=(4*n,t,7))
        def total(order):
            w,b=np.mean([enumerated(x,p) for p in order.reshape(4,n)],0)
            return w+3*b/11
        np.testing.assert_allclose(total(np.arange(4*n)),total(g.permutation(4*n)))
    for t,n in [(4,20),(8,100),(32,200)]:
        m=4*n
        x=g.normal(size=(m,t,9))
        z=x.mean(1)
        a=g.normal(size=(m,t))
        fails=g.binomial(t,.02,size=m)
        slot=g.integers(0,5,size=(m,t))
        aux=np.column_stack((g.uniform(.5,1.5,size=m)*t,a.sum(1),(a*a).sum(1),
                             *[(slot==j).sum(1) for j in range(5)]))
        u=control(aux,t)
        starts=g.permutation(m).reshape(4,n)
        power=np.square(x).sum((1,2))
        picks,proof=choose(z,power,t,aux,fails,starts,72)
        again,copy=choose(z,power,t,aux,fails,starts,72)
        assert proof==copy and np.array_equal(picks,again)
        assert any(y['swaps']>0 for y in proof['groups'])
        c=np.bincount(picks.ravel(),minlength=m)
        assert proof['multiplicity']==np.bincount(c,minlength=5).tolist()
        for ids,begin,y in zip(picks,starts,proof['groups'],strict=True):
            assert len(np.unique(ids))==n and np.array_equal(np.sort(fails[begin]),np.sort(fails[ids]))
            assert np.all(np.abs(u[ids].sum(0))<=np.maximum(1.,np.abs(u[begin].sum(0)))+1.e-8)
            assert y['final']<=y['original']*(1+1.e-13)
            r=x[ids].reshape(-1,x.shape[-1])
            d=r.mean(0)-x.mean((0,1))
            mse=np.sum(d*d)+3*np.square(r-r.mean(0)).sum()/(len(r)*(len(r)-1))
            np.testing.assert_allclose(y['final']/n**2,mse)
        single=np.zeros(m,np.int64)
        for f in [fails,single]:
            bad=starts.copy()
            bad[1]=bad[0]
            try:
                choose(z,power,t,aux,f,bad,72)
            except AssertionError:
                pass
            else:
                raise AssertionError('repeated start')
    print('12-row exact checks, six lengths, fixed RNG, constraints and rejection passed')


if __name__=='__main__':
    main()

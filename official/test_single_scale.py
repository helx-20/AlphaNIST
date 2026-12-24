import numpy as np
from single_scale import totals


def main():
    rng=np.random.default_rng(1300)
    x=rng.normal(size=(64,13))
    y=rng.normal(size=(64,2))
    a=totals(x@x.T,y)
    np.testing.assert_allclose(a['variance'],x.var(0,ddof=1).sum())
    np.testing.assert_allclose(a['second'],a['variance']+a['signal'])
    r=[]
    for i in range(64):
        keep=np.arange(64)!=i
        u=np.mean([y[keep&(np.arange(64)%4==j)].mean(0) for j in range(4)],0)
        r.append(u/x[keep].var(0,ddof=1).sum())
    r=np.array(r)
    for j,k in enumerate(('current','weighted')):
        z=a['methods'][k]
        np.testing.assert_allclose(z['min_delete'],r[:,j].min())
        np.testing.assert_allclose(z['max_delete'],r[:,j].max())
        np.testing.assert_allclose(z['se']**2,sum(np.var(t[:,j])*15 for t in (r[i::4] for i in range(4))))
    print('two-rank sum trace, four-stratum delete-one and ratio checks passed')


if __name__=='__main__':
    main()

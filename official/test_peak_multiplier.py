import numpy as np
from peak_multiplier import calc,sample,fit,check,cohorts,GRID


def main():
    rng=np.random.default_rng(12563)
    n=119
    t=np.arange(n)%5
    b=t*10+rng.integers(3,size=n)
    h=rng.integers(4,size=n)
    f=(rng.random((2,n))<.15).astype(int)
    c=rng.integers(1,351,size=f.shape)
    s=np.exp(rng.uniform(-5.,0.,size=n))
    d=sample(t,s,b,h,f,c)
    grid,a=fit(d)
    assert len(grid)==len(GRID)**2==25 and calc(d,a)[2]==min(v['objective'] for v in grid)
    assert sum(m['n'] for m in cohorts(d)['counts'])==n
    for pair in [(1,1),(8.,.5),(.5,2.),a]:
        x,j,m=calc(d,pair,True)
        np.testing.assert_allclose(x,calc(d,pair),rtol=1.e-12)
        assert m['qmax']<=2 and abs(sum(m['share'])-1)<1.e-10
        for i in range(n):
            e=np.zeros(n)
            e[i]=1.e-5
            diff=(calc(d,pair,w=1+e)-calc(d,pair,w=1-e))/(2.e-5)
            np.testing.assert_allclose(diff,j[i],rtol=1.e-5,atol=1.e-8)
    for a in [(1,1),(1,2),(2,2),(.5,8)]:
        v=check(d,a,96)
        assert len(v['tests'])==15 and v['critical']>0
        if a==(2,2):
            assert not v['tests']['trained_any_variance']['live']
    # No peaks eliminates the entire family of changes.
    d=sample(t,s,b,np.zeros(n,dtype=int),f,c)
    assert fit(d)[1]==[1.,1.]
    assert check(d,(8,8),96)['critical']==0
    print('25 mappings, 476 slot derivatives, five joint comparisons and ties passed')


if __name__=='__main__':
    main()

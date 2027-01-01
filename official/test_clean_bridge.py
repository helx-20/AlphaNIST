import numpy as np
from clean_bridge import variance,count,Z
from statistics import NormalDist


def test():
    assert abs(NormalDist().inv_cdf(1-.05/6)-Z)<1e-10
    r=np.random.default_rng(13288)
    for _ in range(120):
        n=int(r.integers(8,320))
        a,b=r.integers(4,size=(2,n))
        ids=r.integers(5,size=n)
        ok=r.random(n)<.9
        m=count(a,b,ok)
        for j in range(4):
            for k in range(4):
                assert m[j,k]==((a==j)&(b==k)&ok).sum()
        dd=(b==0).astype(int)-(a==0)
        u=np.unique(ids)
        w=np.array([dd[ids==i].sum()-dd.mean()*sum(ids==i) for i in u])
        slots,v=variance(ids,a,b)
        assert slots==len(u) and abs(v-w.var(ddof=1)*slots)<1e-9
        assert variance(ids,b,a)==(slots,v)
        assert variance(ids,a,a)==(slots,0)
    print("PASS: old to new panel, 120 clustered examples")


if __name__=='__main__':
    test()

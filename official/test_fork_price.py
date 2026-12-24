"""Exhaustive constrained product checks, including ties and empty inventories."""
from itertools import combinations,product
import numpy as np
from fork_price import top,curve


def enumerate_cost(groups,k):
    arms=[]
    for x,y in groups:
        options=[]
        for i in range(min(len(x),k)+1):
            for p in combinations(range(len(x)),i):
                options.append([x[list(p)].sum(),y[list(p)].sum()])
        arms.append(options)
    values=np.array(list(product(*arms))).sum(1)
    x,y=values.T
    f=(1+x)*(1-y)
    for i in np.where(f<=f.min()+1.e-14)[0]:
        a=(1-y[i])/(1+x[i])
        direct=sum((g-a*d)[top(g-a*d,k)].sum() for d,g in groups)
        assert abs(direct-(y[i]-a*x[i]))<1.e-12
    return f.min()


def test():
    rng=np.random.default_rng(754)
    assert top(np.array([-5,-1,0,1,1,0,1]),2).tolist()==[3,4]
    count=0
    for n in range(5):
        for cap in range(4):
            for j in range(48):
                values=rng.integers(0,10,size=(2,2,n))/100
                groups=list(values)
                ref=enumerate_cost(groups,cap)
                r=curve(groups,cap)
                q=curve(groups,cap,33)
                assert r['bound']<=ref+1.e-10 and r['best']>=ref-1.e-10
                assert q['fine']<=r['fine']+1.e-10 and r['fine']<=r['coarse']+1.e-10
                assert abs(q['fixed']-r['fixed'])<1.e-14
                count+=1
    # Being a fixed point is not sufficient. With C=V=1 there is one optional fork.
    # Cost .2, gain .18. Both selections are self-consistent, but 1.2*.82 < 1.
    q=curve([(np.array([.2]),np.array([.18]))],1)
    assert q['fixed']==1 and abs(q['best']-.984)<1.e-12
    print(count,'optimal subsets, ranking ties, product bounds and fixed-point counterexample ok')


if __name__=='__main__':
    test()

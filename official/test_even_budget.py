"""Every feasible allocation is compared against the arithmetic lower bound."""
from fractions import Fraction
from itertools import product
import numpy as np
from even_budget import Q,Budget,pick

def run():
    rng=np.random.default_rng(117456)
    checks=0
    for j in range(50):
        n=5
        counts=rng.integers(0,4,(n,5))
        counts[:,0]+=1
        counts[0,1]+=1
        counts[1,2]+=1
        counts[counts[:,1:].sum(1)==0,2]+=1
        counts[:,0]=counts.sum(1)
        m=np.array([1,2,1,3,3])
        rng.shuffle(m)
        g=Budget(counts,m)
        values=[]
        for a,b,c,d,e in counts.tolist():
            f=b+c+d+e
            values.append([Fraction(z*(a-f),a*(a-1)) for z in (b,f-b)])
        targets=[sum(v[k]*mi for v,mi in zip(values,m.tolist())) for k in (0,1)]
        val=[[v[k]*(2*n)/targets[k] for k in (0,1)] for v in values]
        for i,v in enumerate(val):
            for k in (0,1):
                assert int(g.lo[i,k])<=v[k]*Q<=int(g.hi[i,k])
        opt=None
        for x in product([1,2,3],repeat=n):
            if sum(x)!=2*n or sum(i>1 for i in x)<g.need:
                continue
            if any(sum(v[k]*t for v,t in zip(val,x))<2*n for k in (0,1)):
                continue
            score=sum((a*t)**2+(b*t)**2 for (a,b),t in zip(val,x))*Q
            opt=score if opt is None else min(opt,score)
            checks+=1
        for _ in range(10):
            rates=rng.integers(0,200*Q,3).tolist()
            lb,plan=g.exact(rates)
            assert lb<=opt
        out,r=g.solve()
        assert np.array_equal(g.check(r),out)
        assert r['floor']<=opt<=r['integer'][1]
    assert pick(4,4,np.zeros(3,np.int64),np.zeros(3,np.int64),0).tolist()==[4,2,1]
    print('feasible allocations',checks,'rational, discrete and dual bounds OK')

if __name__=='__main__':
    run()

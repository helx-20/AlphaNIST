"""Check exact finite allocations and integer witnesses without relying on solver tolerances."""
from fractions import Fraction
from itertools import product
from copy import deepcopy
import numpy as np
from even_budget import Q
from minmax_budget import simplex,Portfolio


def test():
    rng=np.random.default_rng(900_053)
    cases=valid=0
    for j in range(16):
        n=6
        h=rng.integers(0,4,(n,5))
        h[:,0]+=1
        h[0,1]+=1
        h[1,4]+=1
        h[h[:,1:].sum(1)==0,1]+=1
        h[-1]=[27,0,0,0,0]
        h[:,0]=h.sum(1)
        m=np.array([1,2,2,3,3,1])
        rng.shuffle(m[:5])
        z=Portfolio(h,m)
        obs=[]
        for a,b,c,d,e in h.tolist():
            f=b+c+d+e
            obs.append([Fraction(k*(a-f),a*(a-1)) for k in (b,c+d+e,f)])
        sums=[sum(r[k]*i for r,i in zip(obs,m.tolist())) for k in range(3)]
        sq=[sum((r[k]*i)**2 for r,i in zip(obs,m.tolist())) for k in range(3)]
        optimum=None
        for u in product([1,2,3],repeat=n-1):
            x=[*u,1]
            if sum(x)!=2*n or sum(a>1 for a in x)<z.need:
                continue
            if any(sum(r[k]*i for r,i in zip(obs,x))<sums[k] for k in (0,1)):
                continue
            v=[Q*n*sum((r[k]*i)**2 for r,i in zip(obs,x))/sq[k] for k in range(3)]
            lb,ub=z.pay(np.array(u))
            assert all(a<=b<=c for a,b,c in zip(lb,v,ub))
            if optimum is None or max(v)<optimum:
                optimum=max(v)
            valid+=1
        for _ in range(10):
            p=[simplex(rng.uniform(size=3)),rng.integers(0,5*Q,3).tolist()]
            low,_=z.exact_plan(p)
            assert low<=optimum
        got,r=z.solve()
        assert r['floor']<=optimum<=r['upper']
        assert (got==z.check(r)).all() and got[-1]==1
        for key in ('floor','upper','slack','dual','integer'):
            trial=deepcopy(r)
            if key in ('dual','integer'):
                trial[key][0][0]+=1
            elif key=='slack':
                trial[key][0]-=1
            else:
                trial[key]+=1
            try:
                z.check(trial)
            except AssertionError:
                pass
            else:
                raise AssertionError(key)
        cases+=1
    print('minimax',cases,'exact cases',valid,'feasible allocations',5*cases,'mutations passed')


if __name__=='__main__':
    test()

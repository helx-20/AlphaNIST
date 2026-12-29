"""Exhaustively compare the vectorized calculation to literal leave-one-out."""
from itertools import product
import numpy as np
from hundred_transfer import score,merge,ORDERS,BANDS


def literal(x,u):
    out=score(x,u)
    seen=[0]*4
    oracle=[0]*4
    errors=np.zeros((4,6),int)
    for i in range(len(x)):
        ids=[j for j in range(len(u)) if u[j]==u[i] and j!=i]
        f=[sum(x[j,m] for j in ids) for m in range(3)]
        b=4-f.count(min(f)) if ids else 0
        seen[b]+=1
        for h,order in enumerate(ORDERS):
            which=min(order,key=lambda j:f[j])
            errors[b,h]+=x[i,which]
            with_target=min(order,key=lambda j:f[j]+x[i,j])
            oracle[b]+=x[i,with_target]
    for k,d in enumerate(out):
        assert d['trials']==seen[k] and d['priorities']==errors[k].tolist()
        assert d['oracle_sixths']==oracle[k]
    return out


if __name__=='__main__':
    for n in (1,2,3,4):
        # Pack all possible two- through four-lane panels as separate initial states.
        y=np.array(list(product((0,1),repeat=3*n))).reshape(-1,3)
        u=np.arange(len(y))//n
        got=score(y,u)
        pieces=[literal(x,np.zeros(n,int)) for x in y.reshape(-1,n,3)]
        q=merge(pieces)
        assert [q[k] for k in BANDS]==got
        p=np.random.default_rng(103197+n).permutation(len(y))
        assert got==score(y[p],u[p])
    rng=np.random.default_rng(103097)
    for _ in range(64):
        literal(rng.integers(0,2,(50,3)),rng.integers(0,10,50))
    print('4680 exhaustive panels and 64 mixed panels OK')

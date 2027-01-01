"""Independently enumerate integer solutions and all phases on small fixed finite populations."""
from itertools import product,permutations
import numpy as np
from piece_budget import counts,energy,exact,even


def test_prices():
    rng=np.random.default_rng(14023)
    for k,d,m in [(4,2,4),(6,3,4),(6,4,4),(5,4,4),(4,4,4)]:
        cfg=np.array([z for z in product(range(1,k+1),repeat=m) if sum(z)*d==m*k])
        for _ in range(26):
            v=rng.integers(0,13,m).astype(float)
            c=counts(v,d,k)
            np.testing.assert_allclose((v/c).sum(),(v[None,:]/cfg).sum(1).min())


def test_exact():
    # Two rows per column; includes singleton quota classes with nonzero mean.
    for vals,d,k,c in [([2,-1,3,0,-2,6],2,4,[1,2,3]),([2,2,7,10,7,3],2,4,[1,1,4]),
                       ([5,-8,2,11,0,8,-7,4],4,5,[1,1,1,2]),([1,-2,3,-1],2,4,[1,3])]:
        x=np.asarray(vals,float)
        g=x.reshape(-1,2)
        a,b=energy(g.sum(1),(g**2).sum(1),2)
        z=exact(a,b,np.array(c),d,2,k)
        ix=np.repeat(c,2)
        options=[list(permutations(np.where(ix==j)[0])) for j in np.unique(ix)]
        samples=[]
        raw=[]
        for seq in product(*options):
            order=np.concatenate(seq)
            labels=np.repeat(order,ix[order])
            for shift in range(k):
                batch=labels[shift::k]
                assert len(batch)==len(set(batch))==len(x)//d
                samples.append(((x[batch]-x.mean())*k/ix[batch]).sum()/len(x))
                raw.append((x[batch]*k/ix[batch]).sum()/len(x))
        pure=exact(g.sum(1),(g*g).sum(1),np.array(c),d,2,k)
        np.testing.assert_allclose([np.mean(raw),np.var(raw)],[x.mean(),pure['scalar']],atol=1.e-12)
        np.testing.assert_allclose([np.mean(samples),np.var(samples)],[0.,z['scalar']],atol=1.e-12)
    np.testing.assert_allclose([even(8),even(16)],[22/21,1.1])


if __name__=='__main__':
    test_prices()
    test_exact()
    print('PASSED 130 integer optima and exact small-pool variance with class imbalance')

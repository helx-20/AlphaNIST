"""Verify four methods, floors, exact inclusion under all offsets and HT estimation."""
from collections import Counter
from itertools import permutations
import numpy as np
from scipy.optimize import minimize
from center_select import schedule,sequence,choose,systematic,probabilities,ARMS,serial

items=list(schedule('formal'))
assert Counter(map(sequence,items))==Counter({k:4 for k in permutations(ARMS)})
assert len(set(map(serial,items+list(schedule('pilot')))))==98
rng=np.random.default_rng(113512)
for rep in range(44):
    n=24 if rep<36 else 16384
    a=rng.normal(size=(n,32))*np.exp(rng.normal(0,1.15,(n,1)))
    mx=rng.uniform(.6,2.1,n)
    w=(mx*rng.uniform(.35,1,n))
    z=np.column_stack([w*32,a.sum(1),(a*a).sum(1)])
    before=z.copy()
    x=w**2*((a-a.mean())**2).sum(1)
    p,cert=probabilities(z,mx)
    assert np.array_equal(z,before)
    for rank in range(2):
        sel,g,u=choose(items[rep],rank,p)
        if rank==0:
            j=g
        assert j==g and all(len(np.unique(y))==n//4 for y in sel.values())
        assert all(np.array_equal(y,choose(items[rep],rank,p)[0][k]) for k,y in sel.items())
    if rep>=36:
        continue
    h=rng.normal(size=(n,7))
    for k,q in p.items():
        np.testing.assert_allclose(cert['predicted'][k],(x/q).sum()/x.sum()/4,rtol=1e-11)
        if k=='P':
            np.testing.assert_allclose(np.mean(h.reshape(4,n//4,7).sum(1),0),h.sum(0)/4.)
            continue
        order=rng.permutation(n)
        end=np.unique(np.r_[0.,q[order].cumsum()[:-1]%1,1.])
        inc=np.zeros(n)
        total=np.zeros(7)
        power=0.
        for l,r in zip(end[:-1],end[1:],strict=True):
            if r-l<1e-12:
                continue
            ix=systematic(q,order,(l+r)/2)
            inc[ix]+=r-l
            total+=(r-l)*np.sum(h[ix]*(.25/q[ix,None]),0)
            power+=(r-l)*np.sum(x[ix]*(.25/q[ix])**2)
        np.testing.assert_allclose(inc,q,atol=5e-12)
        np.testing.assert_allclose(total,h.sum(0)/4,atol=1e-9)
        np.testing.assert_allclose(power,x@(1./q)/16,atol=1e-9)
    for k in ('W','M'):
        M=np.ones((1,n)) if k=='W' else np.vstack([np.ones(n),z[:,1:2].T/z[:,1:2].std(0)[:,None]])
        res=minimize(lambda y:np.sum(x/y)/x.sum()/4,np.full(n,.25),jac=lambda y:-x/y**2/x.sum()/4,
                     method='SLSQP',bounds=[(max(.125,v/11.16),1.) for v in mx],
                     constraints={'type':'eq','fun':lambda y:M@(y-.25),'jac':lambda y:M},
                     options={'maxiter':500,'ftol':1e-11})
        assert res.success and abs(res.fun-cert['predicted'][k])<1e-6
print('36 finite offset enumerations, 72 optimizations, 8 full-size pools, 24 permutations OK')

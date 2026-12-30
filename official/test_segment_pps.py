"""Enumerate offset intervals and independently solve small constrained allocation examples."""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from segment_pps import proportional,optimal,measure,laws,MODES
from segment_pps_stats import read,stats

rng=np.random.default_rng(970206)
for _ in range(24):
    n=24
    e=np.exp(rng.normal(0,2,n))
    a=rng.normal(0.,.5,(n,32))
    z=np.column_stack([rng.uniform(5,50,n),a.sum(1),(a*a).sum(1)])
    h=rng.normal(size=(n,7))
    f=rng.permutation(n)==0
    d=measure(e,z,f)
    q,duals=laws(e,z,f)
    for k,x in q.items():
        p=rng.permutation(n)
        cuts=x[p].cumsum()
        end=np.unique(np.r_[0.,cuts[:-1]%1,1.])
        # Condition on any one ordering, integrate over the single uniform offset.
        inc=np.zeros(n)
        total=np.zeros(7)
        power=0.
        for l,r in zip(end[:-1],end[1:],strict=True):
            if r-l<1e-12:
                continue
            ix=p[np.searchsorted(cuts,np.arange(n//4)+(l+r)/2,side='right')]
            assert len(np.unique(ix))==n//4
            inc[ix]+=r-l
            total+=(r-l)*np.sum(h[ix]*(.25/x[ix,None]),0)
            power+=(r-l)*np.sum(e[ix]*(.25/x[ix])**2)
        np.testing.assert_allclose(inc,x,atol=5e-12)
        np.testing.assert_allclose(total,h.sum(0)/4,atol=1e-9)
        np.testing.assert_allclose(power,e@(1./x)/16,atol=1e-10)
    for j,k in enumerate(('exact','center','both')):
        g=np.column_stack([np.ones(n),z[:,1:]])[:,:j+1]
        unit=e/e.sum()
        fit=minimize(lambda b:unit@(1./b)/4,np.full(n,.25),jac=lambda b:-unit/(4*b*b),
                     method='SLSQP',bounds=[(.125,1.)]*n,
                     constraints=[dict(type='eq',fun=lambda b:g.T@(b-.25),jac=lambda b:g.T)],
                     options={'ftol':1.e-12,'maxiter':1000})
        assert fit.success
        np.testing.assert_allclose(fit.fun,unit@(1/q[k])/4,atol=1e-6)
        if j:
            assert duals[j-1]<=fit.fun+1.e-9
f=Path(__file__).with_name('segmentPPS97.json')
if f.is_file():
    t,gap=read(f.read_bytes())
    d=stats(t)
    assert d['family']==7 and d['pairs']==96
    assert len(d['rows'])==8
    print('observed',d['critical'],gap.max())
print('192 offset enumerations and 72 independent optimizations passed')

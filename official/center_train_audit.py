"""Primal and weak-duality check independent of the training solver and its returned price."""
import numpy as np


def confirm(q,s,score,lower):
    assert q.shape==s.shape==score.shape==lower.shape and len(q)%4==0
    assert np.isfinite(q).all() and np.all((score>0)&(q>=lower)&(q<=1))
    assert abs(q.sum()-len(q)/4)<1.e-8
    np.testing.assert_allclose(np.dot(s,q),.25*s.sum(),rtol=1e-11,atol=1e-8)
    a=(s-s.mean())/s.std()
    e=score**2/np.mean(score**2)
    assert max(abs((q-.25).mean()),abs(a@(q-.25)/len(a)))<1e-11
    primal=(e/q).mean()/4
    # Any affine price gives a lower bound, not just an optimizer's price.
    def dual(x):
        p=x[0]+x[1]*a
        z=np.ones_like(q)
        i=p>e
        z[i]=np.maximum(lower[i],np.sqrt(e[i]/p[i]))
        lo=np.mean(e/z+p*(z-.25))/4
        return -lo,np.array([(.25-z).mean(),(.25-z)@a/len(a)])/4
    price=np.array([1.,0.])
    free=(q>lower+2.e-6)&(q<1.-2.e-6)
    if free.sum()>=2:
        inner=np.stack((np.ones(free.sum()),a[free]),axis=1)
        fit,_,rank,_=np.linalg.lstsq(inner,e[free]/q[free]**2,rcond=None)
        if rank==2:
            price=fit
    gap=primal+dual(price)[0]
    if gap>=2.e-5:
        from scipy.optimize import minimize
        est=minimize(dual,[1.,0.],method='L-BFGS-B',jac=True,options={'ftol':1e-14,'gtol':1e-11,'maxiter':250})
        gap=primal+dual(est.x)[0]
    assert -1.e-11<=gap<2.e-5,gap
    return gap

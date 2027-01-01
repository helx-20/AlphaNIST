"""Validate selection row by row using a dual lower bound recovered independently of the optimizer."""
import numpy as np


def certificate(q,score,sq,floor,cap):
    assert cap in (.375,.5) and q.shape==score.shape==sq.shape==floor.shape
    assert np.isfinite(q).all() and q.ndim==1 and q.dtype==np.float64
    assert (q>=floor).all() and q.max()<=1 and abs(q.sum()-len(q)/4)<1.e-8
    x=score**2
    x/=x.mean()
    f=sq/sq.mean()
    assert np.mean(q*f)<=cap+1.e-9
    # Fit marginal costs on the interior. Even if the regression is rank-deficient,
    # any nonnegative slope provides a valid lower bound for the constrained problem.
    free=(q>floor+1.e-11)&(q<1.-1.e-11)
    r=x/q**2
    pairs=[]
    if free.any():
        pairs.append((np.median(r[free]),0.))
        if np.ptp(f[free])>1.e-12:
            a,b=np.linalg.lstsq(np.stack((np.ones(free.sum()),f[free]),1),r[free],rcond=None)[0]
            pairs.append((a,max(0.,b)))
    else:
        pairs.append((r[q==floor].max(),0.))
    def lower(a,b):
        c=a+b*f
        u=np.clip(np.sqrt(x/np.maximum(x,c)),floor,1.)
        return float(np.mean(x/u+c*u)-.25*a-b*cap)/4
    obj=float(np.mean(x/q)/4)
    bound=max(lower(a,b) for a,b in pairs)
    # In small all-bound or single-free-row examples a multiplier is not unique.
    if obj-bound>=2.e-7:
        from scipy.optimize import minimize
        def neg(t):
            a,b=t
            c=a+b*f
            u=np.clip(np.sqrt(x/np.maximum(x,c)),floor,1.)
            return -lower(a,b),np.array([.25-u.mean(),cap-(u*f).mean()])/4
        res=minimize(neg,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(None,None),(0,None)],
                     options={'ftol':1.e-14,'gtol':1.e-11,'maxiter':300})
        bound=max(bound,lower(*res.x))
    assert -2.e-9<=obj-bound<2.e-7,(obj,bound)
    return bound

"""Validate half-shift probabilities without importing the sampling optimizer."""
import numpy as np
from center_train_audit import confirm


def reference_w(score, lower):
    # Find the affine interval of the normalizing multiplier in sorted slope changes.
    n=len(score)
    assert n%4==0 and np.all(score>0) and np.all((0<lower)&(lower<.25))
    breaks=np.r_[lower/score,1/score]
    order=breaks.argsort()
    breaks=breaks[order]
    slopes=np.cumsum(np.r_[score,-score][order],dtype=np.longdouble)
    accumulated=np.cumsum(np.r_[0.,np.diff(breaks)*slopes[:-1]],dtype=np.longdouble)
    target=n/4-lower.sum(dtype=np.longdouble)
    k=np.searchsorted(accumulated,target)-1
    assert 0<=k<len(slopes)-1 and slopes[k]>0
    q=np.clip(score*float(breaks[k]+(target-accumulated[k])/slopes[k]),lower,1.)
    assert abs(q.sum()-n/4)<1e-8
    return q


def check(q,s,score,lower,half):
    assert q.shape==s.shape==score.shape==lower.shape
    assert q.dtype==np.float64 and np.all((q>=lower)&(q<=1.))
    assert abs(q.sum()-len(q)/4)<1e-8
    if not half:
        return confirm(q,s,score,lower)
    w=reference_w(score,lower)
    # The W endpoint is recomputed, and M is uniquely recovered from H=(W+M)/2.
    m=2*q-w
    assert (m>=lower-3e-13).all() and (m<=1.+3e-13).all()
    m=np.clip(m,lower,1.)
    gap=confirm(m,s,score,lower)
    residual=s@(q-.25)-.5*(s@(w-.25))
    assert abs(residual)<1.e-8+1e-11*np.abs(s).sum()
    e=score**2
    cost=lambda pi: np.mean(e/pi)/np.mean(e)/4
    assert cost(w)<=cost(q)+1.e-11 and cost(q)<=.5*(cost(w)+cost(m))+1.e-11
    return gap

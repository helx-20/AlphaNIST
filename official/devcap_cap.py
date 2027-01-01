"""Cardinality-constrained importance sampling under an upper bound on the selected second moment."""
import numpy as np
from scipy.optimize import brentq
from pick_select import proportional


def capped(score,sq,floor,cap):
    """Minimize mean(score^2 / q), when mean(q)=1/4 and q.sq <= cap*sum(sq)."""
    assert cap in (.375,.5) and score.shape==sq.shape==floor.shape
    assert score.dtype==sq.dtype==floor.dtype==np.float64
    assert score.ndim==1 and len(score)%4==0 and len(score)>0
    assert all(np.isfinite(z).all() and z.min()>0 for z in (score,sq,floor))
    assert floor.min()>=.125 and floor.max()<.25
    w=proportional(score,floor)
    if w@sq<=cap*sq.sum():
        return w
    x=score**2
    x/=x.mean()
    f=sq/sq.mean()
    top=x/(floor**2)
    n=len(x)
    def at(beta):
        a=x-beta*f
        # For mu<=min(a) all rows have probability 1. Above max(top-beta*f) all are at their floors.
        def choice(mu):
            return np.clip(np.sqrt(x/np.maximum(mu+beta*f,x)),floor,1.)
        mu=brentq(lambda c: choice(c).sum()-n/4,a.min()-1.,(top-beta*f).max()+1.,xtol=5.e-16)
        q=choice(mu)
        assert abs(q.sum()-n/4)<8.e-9
        return q,mu
    # Evaluating the penalized optimum at feasible q=1/4 gives beta * (share-.25) <= 4.
    beta=brentq(lambda b: float(at(b)[0]@f)/n-cap,0.,4./(cap-.25),xtol=5.e-16)
    q,mu=at(beta)
    assert abs(q@f/n-cap)<1.e-10 and abs(q.sum()-n/4)<8.e-9
    dual=np.mean(x/q+mu*(q-.25)+beta*(f*q-cap))/4
    assert abs(np.mean(x/q)/4-dual)<1.e-9
    return q

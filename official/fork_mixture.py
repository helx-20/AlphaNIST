"""Task multipliers with a lower bound per individual slot, for fixed conditional fork lists."""
import numpy as np
from itertools import product


def check(v,m,f):
    assert m.ndim==1 and len(m)<=8 and len(m)>0 and f.shape==v.shape==m.shape
    assert all(np.isfinite(x).all() and (x>0).all() for x in (v,m,f))
    assert abs(m.sum()-1.)<1.e-10 and (f<=1.).all() and m@f<1.-1.e-12


def normalize(v,m,f):
    """Scale up all free tasks proportionally while clamping the rest at the lower bound."""
    check(v,m,f)
    active=np.zeros(len(v),dtype=bool)
    for _ in range(len(m)):
        free=~active
        a=v*((1.-m[active]@f[active])/(m[free]@v[free]))
        a[active]=f[active]
        if (a>=f).all():
            assert abs(m@a-1)<2.e-13
            return a
        active|=a<f
    raise ArithmeticError("unattainable normalization")


def lower(c,b):
    assert c.ndim==1 and b.shape==c.shape and (c>0).all() and (b>0).all()
    return float(np.sqrt(c*b).sum()**2)


def solution(c,b,m,f):
    """Exhaust active sets and certify primal feasibility and complementary slackness."""
    check(c,m,f)
    check(b,m,f)
    c=c/c.sum()
    b=b/b.sum()
    for flags in product((False,True),repeat=len(m)):
        on=np.array(flags)
        if on.all():
            continue
        free=~on
        room=1.-m[on]@f[on]
        cost=c[on]@f[on]
        charge=(b[on]/f[on]).sum()

        def at(z):
            r=np.sqrt(b/(c+z*m))
            scale=room/(r[free]@m[free])
            return room*z+scale**2*charge-cost,scale,r

        if at(0.)[0]>5.e-13:
            continue
        lo,hi=0.,cost/room
        if hi:
            for _ in range(66):
                z=(lo+hi)*.5
                if at(z)[0]>0:
                    hi=z
                else:
                    lo=z
        z=(lo+hi)*.5
        gap,scale,r=at(z)
        a=np.where(on,f,scale*r)
        if (a<f-8.e-14).any():
            continue
        d=c+z*m-scale**2*b/a**2
        if (d[on]<-2.e-12).any():
            continue
        a=np.maximum(a,f)
        assert abs(m@a-1)<1.e-12 and abs(gap)<1.e-11
        assert abs(d[free]).max()<1.e-12
        assert abs(scale**2-(c@a)/(b@(1./a)))<1.e-10
        assert abs(z-d[on]@f[on])<1.e-10
        j=(c@a)*sum(b/a)
        assert lower(c,b)<=j+1.e-10 and j<=1.+1.e-10
        return a
    raise ArithmeticError('no certified optimum')


def fit(c,v,d,g,m,f):
    """Fit on raw units only. v and g have already absorbed the reset task mass."""
    b=v-g
    t=c+d
    assert (d>=0).all() and (b>0).all()
    assert m.shape==f.shape==v.shape==c.shape==g.shape==d.shape
    locked=dict(base=np.ones_like(m),duration=normalize(c/t,m,f),
                factor=normalize(np.sqrt((b/v)/(t/c)),m,f),
                both=solution(t,b,m,f),plain=solution(c,v,m,f))
    for x in locked.values():
        assert np.isfinite(x).all() and (x>=f).all() and abs(m@x-1.)<1.e-10
    for u,w,name in ((t,b,'both'),(c,v,'plain')):
        j=(u@locked[name])*sum(w/locked[name])
        assert all(j<=(u@a)*sum(w/a)*(1.+1.e-10) for a in locked.values())
    return locked

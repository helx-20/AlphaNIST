"""Single-fork conditional calculation and paired frozen-gradient estimates."""
import numpy as np


def donor(x):
    """x: four potential weighted tails (or three uniform survivors, before 4/3)."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or len(x) not in (3,4) or not np.isfinite(x).all():
        raise ValueError('expected three or four finite vectors')
    return float((2 if len(x)==3 else 1)*len(x)*np.square(x-x.mean(0)).sum()/9)


def gain(children):
    """Assumes independent children on the same scale as the unsplit source."""
    x=np.asarray(children,dtype=np.float64)
    if x.ndim!=2 or len(x) not in (2,4) or not np.isfinite(x).all():
        raise ValueError('expected two or four finite vectors')
    return float(np.square(x-x.mean(0)).sum()/len(x))


def paired_gram(aa,bb,dd):
    """Traces for independent paired draws, allowing dependence within each pair.

    A is the no-branch control. DD is Gram(B-A). The off-diagonal U statistic
    estimates the squared mean shift, with no positive-part truncation.
    """
    a,b,d=(np.asarray(x,dtype=np.float64) for x in (aa,bb,dd))
    n=len(a)
    if n<2 or any(x.shape!=(n,n) or not np.isfinite(x).all() or not np.allclose(x,x.T)
                  for x in (a,b,d)):
        raise ValueError('expected matched symmetric Gram matrices')
    def cross(x):
        return float((x.sum()-x.trace())/(n*(n-1)))
    va=float(a.trace()/n-cross(a))
    vb=float(b.trace()/n-cross(b))
    if va<=0 or vb<0:
        raise ValueError('invalid reference or candidate variance')
    shift=cross(d)
    return dict(n=n,control=va,candidate=vb,shift=shift,delta=vb-va+shift,
                reference_norm2=cross(a),relative=(vb-va+shift)/va)

"""One-fork opportunity cost, for independent cycles with a ratio-of-sums target."""
import numpy as np


def rate(total_cost,variance,extra_cost,gain):
    """Fractional change of asymptotic variance at equal physical steps."""
    c,v,d,g=np.broadcast_arrays(*(np.asarray(t,dtype=float) for t in
                                  (total_cost,variance,extra_cost,gain)))
    if not (np.isfinite([c,v,d,g]).all() and (c>0).all() and (v>0).all() and (d>=0).all()):
        raise ValueError('invalid base cost, variance or extension length')
    # A small set of paths can have larger estimated gain than the separately
    # estimated variance. Never truncate a noisy estimate into a plausible one.
    return (c+d)*(v-g)/(c*v)-1.


def pair(grad,remaining,mass,center):
    """Each row contains both futures. Gradients and lengths enter unweighted."""
    y,t,w,g=(np.asarray(x,dtype=float) for x in (grad,remaining,mass,center))
    if not (y.ndim==3 and y.shape[1]==2 and t.shape==y.shape[:2]
            and w.shape==(len(y),) and g.shape==(y.shape[2],)):
        raise ValueError('expected N pairs of gradients and durations')
    if not all(np.isfinite(x).all() for x in (y,t,w,g)) or (t<=0).any() or (w<=0).any():
        raise ValueError('invalid pair')
    diff=y[:,0]-y[:,1]-(t[:,0]-t[:,1])[:,None]*g
    return np.square(w)*np.square(diff).sum(1)/4,t.mean(1)



def cross_pair(grad,remaining,mass,left,right):
    """Multiply two centered contrasts, without discarding negative observed products."""
    gl,d=pair(grad,remaining,mass,left)
    gr,_=pair(grad,remaining,mass,right)
    w=np.asarray(mass,dtype=float)
    t=np.asarray(remaining,dtype=float)
    e=np.asarray(left,dtype=float)-np.asarray(right,dtype=float)
    # Use polarization. The uncentered contributions cancel in the difference.
    k=.25*np.square(w*(t[:,0]-t[:,1]))*(e@e)
    return .5*(gl+gr-k),d


def aggregate(gain,cost):
    g,d=(np.asarray(x,dtype=float) for x in (gain,cost))
    if (g.shape!=d.shape or g.ndim!=1 or not len(g) or (d<=0).any() or
            not np.isfinite([g,d]).all()):
        raise ValueError('invalid grouped gain or cost')
    return dict(forks=len(g),gain=float(g.sum()),extra_steps=float(d.sum()),
                per_step=float(g.sum()/d.sum()))

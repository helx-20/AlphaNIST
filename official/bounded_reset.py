"""Shape reset probabilities with per-task bounds. No change to the PPO target."""
import numpy as np
import torch


LIMITS={'bandfloor':None,'bandlimit':4.}


def allocate(cells,score,method):
    """Set q/p = clip(c * score, .5, upper), solving for one c per task."""
    cap=LIMITS[method]
    assert cells.ndim==1 and cells.shape==score.shape and score.dtype==torch.float64
    assert cells.device.type==score.device.type=='cpu'
    assert torch.isfinite(score).all() and (score>0).all()
    task=cells.long()%5
    n=torch.bincount(task,minlength=5)
    assert n.min()>0
    p=.2/n[task].double()
    # The upper bracket makes every ratio >= 1. Use a vector of five bisections.
    low=score.new_zeros(5)
    high=low.scatter_reduce(0,task,score.reciprocal(),'amax')
    assert torch.isfinite(high).all()
    def relative(c):
        return (score*c[task]).clamp(min=.5,max=cap)
    for _ in range(72):
        mid=(low+high)*.5
        total=score.new_zeros(5).scatter_add_(0,task,relative(mid))
        small=total<n
        low,high=torch.where(small,mid,low),torch.where(small,high,mid)
    r=relative((low+high)*.5)
    q=p*r
    check=q.new_zeros(5).scatter_add_(0,task,q)
    assert (q>=p*.5).all() and (cap is None or (q<=cap*p).all())
    torch.testing.assert_close(check,torch.full_like(check,.2),atol=1.e-13,rtol=0)
    return q


def from_knots(scores,cap):
    """Independent check for one task by integrating the slope between knots."""
    x=np.asarray(scores,dtype=np.longdouble)
    assert x.ndim==1 and x.size and np.all(np.isfinite(x)&(x>0))
    points=np.longdouble(.5)/x
    slope=x
    if cap is not None:
        assert cap>1.
        points=np.r_[points,cap/x]
        slope=np.r_[x,-x]
    order=np.argsort(points,kind='stable')
    points=points[order]
    slope=np.cumsum(slope[order])
    amount=np.cumsum(np.diff(points,prepend=np.longdouble(0))*np.r_[np.longdouble(0),slope[:-1]])
    need=np.longdouble(len(x))*.5
    # The integrated amount is the ratio sum above the 1/2 floor.
    k=int(np.searchsorted(amount,need,'left'))-1
    assert k>=0 and slope[k]>0
    c=points[k]+(need-amount[k])/slope[k]
    q=np.asarray(np.clip(c*x,.5,cap)*np.longdouble(.2)/len(x),dtype=np.float64)
    assert abs(q.sum()-.2)<1.e-13
    return q

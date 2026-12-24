"""Budgeted source lists for an additive, positive product objective."""
import numpy as np


def top(score,limit):
    """Only positive scores. Use the original permutation for ties."""
    assert score.ndim==1 and np.isfinite(score).all() and limit>=0
    order=np.argsort(-score,kind='stable')[:limit]
    return order[score[order]>0]


def curve(groups,k,levels=9):
    """Certified bracket from finitely many supporting lines. Each group has its own cap k."""
    assert groups and k>=0 and levels>=2
    for x,y in groups:
        assert x.ndim==1 and x.shape==y.shape and (x>=0).all() and (y>=0).all()
        assert np.isfinite(x).all() and np.isfinite(y).all()
    xmax=sum(x[top(x,k)].sum() for x,y in groups)
    ymax=sum(y[top(y,k)].sum() for x,y in groups)
    assert ymax<1.
    low=(1-ymax)/(1+xmax)
    # For any feasible S and any u, y(S)-u*x(S) is no larger than the selected sum.
    supports=[]
    points=[]
    levels=np.linspace(low,1.,levels)
    for u in levels:
        q=[top(y-u*x,k) for x,y in groups]
        x1=sum(x[i].sum() for (x,y),i in zip(groups,q,strict=True))
        y1=sum(y[i].sum() for (x,y),i in zip(groups,q,strict=True))
        supports.append(y1-u*x1)
        points.append((x1,y1,(1+x1)*(1-y1)))
    points=np.array(points)
    intercept=np.r_[ymax,np.array(supports)]
    slopes=np.r_[0.,levels]
    # The minimum of (1+x)(1-min_i(b_i+u_i*x)) is attained at an endpoint
    # or an intersection of lines: on each segment the lower bound is concave.
    s=slopes[:,None]-slopes
    h=intercept-intercept[:,None]
    use=s>0
    crossing=h[use]/s[use]
    grid=np.r_[0.,xmax,crossing[(crossing>0)&(crossing<xmax)]]
    upper=(intercept+grid[:,None]*slopes).min(1)
    lower=float(((1+grid)*(1-upper)).min())
    best=float(min(1.,points[:,2].min()))
    fixed=float(points[-1,2])
    simple=float(xmax*ymax-np.prod(points[-1,:2]))
    assert lower<=best+1.e-12 and best<=fixed+1.e-12 and fixed-lower<=simple+1.e-11
    return dict(xmax=float(xmax),ymax=float(ymax),low=float(low),fixed=fixed,best=best,
                bound=lower,coarse=max(0.,simple),fine=max(0.,fixed-lower),possible=max(0.,fixed-best))

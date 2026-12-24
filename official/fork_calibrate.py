"""Cross-fit two calibration factors from complete paired training episodes."""
import numpy as np

GAIN=np.array([1000.,3000.,6000.,12000.,24000.])
STEP=np.array([16.,32.,64.,128.])
CELLS=(len(GAIN)+1)*(len(STEP)+1)
PRIOR=128


def bins(p):
    assert p.ndim==2 and p.shape[1]==2 and np.isfinite(p).all() and np.all(p>0)
    i=np.searchsorted(GAIN,p[:,0],side='right')
    j=np.searchsorted(STEP,p[:,1],side='right')
    return i*(len(STEP)+1)+j


def fit(p,y,prior=PRIOR):
    """Group multipliers around pooled actual/predicted sums. Signed labels retained."""
    assert y.shape==p.shape and (y[:,1]>=1).all() and np.isfinite(y).all() and prior>0
    cell=bins(p)
    total=y.sum(0)/p.sum(0)
    assert np.isfinite(total).all() and total.min()>0
    counts=np.bincount(cell,minlength=CELLS)
    # Shrink ratios of totals to the overall ratio, using a fixed pseudo-count.
    factor=np.broadcast_to(total,(CELLS,2)).copy()
    for i,n in enumerate(counts):
        if n:
            use=cell==i
            ratio=y[use].sum(0)/p[use].sum(0)
            factor[i]=np.maximum(0.,(ratio*n+prior*total)/(n+prior))
    return dict(total=total.tolist(),scale=factor.tolist(),count=counts.tolist(),n=len(cell),prior=prior)


def predict(p,fit):
    cell=bins(p)
    d=p*np.asarray(fit['scale'])[cell]
    d[:,1]=d[:,1].clip(1,350)
    assert np.isfinite(d).all() and (d[:,0]>=0).all()
    return d,np.asarray(fit['count'])[cell]


def partitions(ids):
    # Consecutive groups of four batches contain all four ages; both ranks stay together.
    x=np.asarray(ids)
    assert (x>=4000).all() and (x<4064).all()
    return ((x-4000)//4)%4

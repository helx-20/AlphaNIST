"""Two-phase totals for fixed pre-action ranks and covariance at each cumulative cut."""
import numpy as np


def estimate(labels,observed,known,sample,predicted,groups=5):
    # label order = extra time, centered gradient variance saved.
    n=len(labels)
    k=int(sample.sum())
    assert 0<=k<=n and (k>=2 or k==n)
    assert labels.shape==sample.shape==known.shape==(n,)
    assert observed.shape==predicted.shape==(n,2) and np.isfinite(predicted).all()
    assert labels.dtype.kind in 'iu' and (labels>=0).all() and (labels<groups).all()
    assert known.dtype==sample.dtype==bool and np.isfinite(observed[sample|known]).all()
    out=[]
    for pred in (np.zeros_like(predicted,dtype=float),predicted):
        # Inactive sample positions remain as zeros, including guaranteed observations.
        census=np.zeros((groups,2))
        np.add.at(census,labels,np.where(known[:,None],observed,pred))
        r=np.zeros((groups,k,2))
        at=labels[sample]
        residual=np.where(known[sample,None],0.,observed[sample]-pred[sample])
        r[at,np.arange(k)]=residual
        increment=census+r.sum(1)*(n/k if k else 1.)
        z=r.cumsum(0)
        cov=np.zeros(groups)
        if n>k:
            u=z-z.mean(1,keepdims=True)
            cov=(u[:,:,0]*u[:,:,1]).sum(1)*(n*(n-k)/k/(k-1))
        out.append(np.c_[increment,cov])
    return np.stack(out)


def delta(c,v,sums,n,den):
    """n independent panels each with den candidate starts. sums are means per panel."""
    assert sums.shape[-1]==3 and n>0 and den>0
    dur,gain,cv=np.moveaxis(sums,-1,0)
    d=dur.cumsum(-1)/den
    g=gain.cumsum(-1)/den
    # Positive sign compensates for E[-Dhat Ghat] on the finite roster.
    ref=c*v
    correction=cv/(n*den*den)/ref
    raw=(d*v-(c+d)*g)/ref
    net=raw+correction
    assert np.isfinite(net).all()
    return np.stack((net,np.diff(net,axis=-1,prepend=0.),raw,correction),axis=-1)

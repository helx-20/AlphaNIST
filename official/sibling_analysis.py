"""Trace covariance of sums over all ranked first-action pairs in a two-device batch."""
import numpy as np
from cycle_analysis import HEAD
from cycle_rule import TIMES

REPS=10000
SEED=765077


def cross(gram,multiplicity):
    """Return V(G), V(H), Cov(G,H) and mean-square U-statistics on the same batch draw."""
    n=multiplicity.shape[-1]
    assert gram.shape==(2*n,2*n) and n>1 and np.isfinite(gram).all()
    assert np.all(multiplicity>=0) and (multiplicity.sum(-1)==n).all()
    g=np.stack((gram[:n,:n],gram[n:,n:],gram[:n,n:]))
    x=multiplicity.astype(float)
    s=x@np.diagonal(g,axis1=1,axis2=2).T
    full=np.einsum('bi,kij,bj->bk',x,g,x,optimize=True)
    u=(full-s)/(n*(n-1))
    cov=(s-full/n)/(n-1)
    np.testing.assert_allclose(cov+u,s/n,atol=1.e-9,rtol=1.e-11)
    return cov,u


def relative(c):
    assert c.shape[-1]==3 and np.isfinite(c).all()
    assert np.all(c[...,:2]>0)
    g,h,d=np.moveaxis(c,-1,0)
    assert (d*d<=g*h*(1.+1.e-9)).all()
    return np.stack([(.25*h-d)/g,(h-2.*d)/g],-1)


def measure(grams,reps=REPS,seed=SEED):
    assert grams.ndim==4 and grams.shape[:2]==(4,4)
    n=grams.shape[-1]//2
    assert grams.shape[2:]==(2*n,2*n)
    rng=np.random.default_rng(seed)
    idx=rng.integers(0,n,size=(4,reps,n))
    weights=np.zeros_like(idx)
    for i in range(n):
        weights[:,:,i]=(idx==i).sum(-1)
    weights=np.concatenate((np.ones((4,1,n),int),weights),1)
    parts=np.array([[cross(m,w) for m in rows] for rows,w in zip(grams,weights,strict=True)])
    assert parts.shape==(4,4,2,reps+1,3)
    v=parts[:,:,0]
    av=v.mean(0)
    p=relative(av)
    point=p[:,0,:]
    boot=np.moveaxis(p[:,1:,:],0,1)
    sd=boot.std(0,ddof=1)
    assert np.all(sd>0)
    scale=np.abs((boot-point)/sd)
    level=float(np.percentile(scale.max(axis=(1,2)),95))
    lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
    out={}
    for i,k in enumerate(HEAD):
        r=av[i,0]
        row=dict(g=float(r[0]),h=float(r[1]),cross=float(r[2]),
                 h_mean_sq=float(parts[:,i,1,0,1].mean()),
                 by_age={str(t):v[j,i,0].tolist() for j,t in enumerate(TIMES)})
        for j,s in enumerate(('half','one')):
            y=point[i,j]
            row[s]=dict(change=float(y),se=float(sd[i,j]),single=[float(lo[i,j]),float(hi[i,j])],
                        joint=[float(y-level*sd[i,j]),float(y+level*sd[i,j])])
        out[k]=row
    return dict(repeats=reps,seed=seed,per_age=int(n),joint=8,multiplier=level,arms=out)

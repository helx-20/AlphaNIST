"""Frozen actor-control accounting on the exact same held-out starts and paired post-action paths."""
import numpy as np
from variance_stats import resample,simultaneous
from variance_order import NAMES
from stream_evidence import METRICS
from hermite_runtime import SEED
from variance_stats import normalize,ratios

ROOM=38
KEYS=('control',)+tuple(key+'_'+method for key in ('control_given','fork_given','combined') for method in NAMES)+('rho',)
assert len(KEYS)==11


def calibration(raw):
    # Four columns are V, B, W, and the unsigned double-center adjustment.
    assert raw.ndim==3 and raw.shape[1:]==(2,4) and np.isfinite(raw).all()
    r=raw.sum(0)
    assert (r[:,0]>0.).all() and (r[:,2]>0.).all() and (r[:,3]>=0.).all()
    alpha=float(r[0,1]/r[0,2])
    assert np.isfinite(alpha)
    return alpha


def row(ref,steps,forks,remain,use,n):
    r=len(ref)
    p=len(forks)
    assert ref.shape==(r,2,4) and forks.shape==(p,2,4)
    assert steps.shape==(r,) and remain.shape==(p,) and use.shape==(p,3)
    assert use.dtype==np.bool_ and use.any(1).all()
    assert (steps>=1).all() and (remain>=1).all() and n>0
    assert np.isfinite(forks).all() and np.isfinite(ref).all()
    assert (ref[:,:,2:]>=0.).all() and (forks[:,:,2:]>=0.).all()
    z=use.T.astype(float)
    out=np.r_[r,steps.sum(),n,z@remain,ref.sum(0).ravel(),(z@forks.reshape(p,8)).ravel()]
    assert out.shape==(ROOM,)
    return out


def old(x):
    a=x[...,6:].reshape(*x.shape[:-1],4,2,4)[...,0]
    return np.concatenate((x[...,:2],a[...,0,:],x[...,2:3],
                           np.concatenate((x[...,3:6,None],a[...,1:,:]),-1).reshape(*x.shape[:-1],9)),-1)


def calculate(x,alpha):
    assert x.ndim==2 and x.shape[1]==ROOM and np.isfinite(x).all() and np.isfinite(alpha)
    assert (x[:,:3]>0.).all() and (x[:,3:6]>=0.).all()
    n=len(x)
    blocks=x[:,6:].reshape(n,4,2,4)
    ref=blocks[:,0]/x[:,0,None,None]
    gains=blocks[:,1:].transpose(0,2,1,3)/x[:,2,None,None,None]
    c=x[:,1]/x[:,0]
    d=x[:,3:6]/x[:,2,None]
    assert (ref[:,:,0]>0.).all() and (ref[:,:,2]>0.).all() and (ref[:,:,3]>=0.).all()
    rho=ref[:,:,1]/np.sqrt(ref[:,:,0]*ref[:,:,2])
    def corrected(a):
        return a[...,0]-2.*alpha*a[...,1]+alpha**2*a[...,2]
    v0=ref[:,:,0]
    v1=corrected(ref)
    j0=c[:,None]*v0
    j1=c[:,None]*v1
    total=c[:,None,None]+d[:,None,:]
    raw=total*(v0[:,:,None]-gains[...,0])
    cv=total*(v1[:,:,None]-corrected(gains))
    assert (v1>0.).all() and (raw>0.).all() and (cv>0.).all()
    rel=j1/j0-1.
    given=cv/raw-1.
    fork=cv/j1[:,:,None]-1.
    combined=cv/j0[:,:,None]-1.
    np.testing.assert_allclose(raw/j0[:,:,None]-1.,ratios(normalize(old(x)))[2],rtol=1.e-10,atol=1.e-13)
    np.testing.assert_allclose((1.+rel[:,:,None])*(1.+fork),1.+combined,rtol=1.e-12)
    y=np.concatenate((rel[:,:,None],given,fork,combined,rho[:,:,None]),2)
    assert y.shape==(n,2,len(KEYS)) and np.isfinite(y).all()
    return y,ref,gains,c,d


def inference(data,alpha,reps=10000):
    assert data.shape==(2,96,ROOM)
    x=resample(data,SEED,reps)
    y,r,g,c,d=calculate(x,alpha)
    out=simultaneous(y,KEYS,SEED)
    assert out['family']==22
    out.update(alpha=alpha,reference=int(x[0,0]),openings=int(x[0,2]),duration=float(c[0]),
               added=d[0].tolist(),moments=r[0].tolist(),gain=g[0].tolist())
    for i,key in enumerate(METRICS):
        v,b,w,adj=r[0,i].tolist()
        cols=out['scales'][key]
        out.setdefault('diagnostics',{})[key]=dict(center_fraction=adj/v,alignment=b/np.sqrt((v+adj)*w),
            descriptive=float(y[0,i,-1]**2),halved=[k for k in ('control',*KEYS[7:10]) if cols[k]['upper']<-.5],
            incremental=[s for s in NAMES if cols['fork_given_'+s]['upper']<0.])
    return out

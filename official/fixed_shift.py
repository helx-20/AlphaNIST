"""Transfer two frozen 72k laws without substituting 72k gradients or reference probabilities."""
import numpy as np

NAMES=('current','uniform','ten','slot')
SCALES=('raw','adam')
SEED=8025128


def contributions(x,slot,steps,values):
    assert x.ndim==2 and x.shape[1]==4 and x.dtype==np.float64
    assert np.isfinite(x).all() and x.min()>0 and np.allclose(x.sum(0),1.,rtol=0.,atol=2.e-11)
    assert slot.shape==steps.shape==(len(values),) and values.shape[1:]==(2,)
    assert np.issubdtype(slot.dtype,np.integer) and ((slot>=0)&(slot<len(x))).all()
    assert np.isfinite(values).all() and ((steps>0)&(steps<=350)).all() and (steps==steps.astype(int)).all()
    u=x[slot]/x[slot,:1]
    w=np.concatenate([(u*steps[:,None])[...,None],values[:,None,:]/u[...,None]],axis=2)
    assert np.isfinite(w).all()
    return w,u


def summarize(x,slot,steps,values,block,n):
    w,u=contributions(x,slot,steps,values)
    assert len(w) and block.shape==slot.shape and np.issubdtype(block.dtype,np.integer)
    assert ((block>=0)&(block<n)).all()
    a=np.column_stack([np.bincount(block,minlength=n),*[np.bincount(block,weights=t,minlength=n)
                                              for t in w.reshape(len(w),12).T]])
    assert a.shape==(n,13) and np.isfinite(a).all()
    diag={}
    for j,k in enumerate(NAMES):
        r=u[:,j]
        diag[k]=dict(max_ratio=float(np.max(x[:,j]/x[:,0])),observed_max=float(r.max()),
                     inverse_max=float(np.max(x[:,0]/x[:,j])),mass=float(r.mean()),
                     effective=float(r.sum()**2/(r@r)))
    return a,diag


def estimates(t):
    assert t.ndim==2 and t.shape[1]==13 and np.isfinite(t).all() and np.min(t[:,0])>0
    v=(t[:,1:]/t[:,:1]).reshape(-1,4,3)
    assert v.min()>0 and np.isfinite(v).all()
    j=v[:,:,:1]*v[:,:,1:]
    ratio=j[:,2:,None,:]/j[:,None,:2,:]-1
    assert np.isfinite(ratio).all()
    return v,j,ratio.reshape(-1,8)


def analyze(t,seed=SEED):
    assert t.shape==(288,13) and np.isfinite(t).all() and (t[:,0]>=0).all()
    assert (t[:,0]==t[:,0].astype(int)).all() and (t[t[:,0]==0,1:]==0).all()
    m,j,r=estimates(t.sum(0,keepdims=True))
    gen=np.random.default_rng(seed)
    idx=(gen.integers(96,size=(10000,3,96))+96*np.arange(3)[None,:,None]).reshape(10000,288)
    y=np.vstack([estimates(t[sl].sum(1))[2] for sl in np.array_split(idx,40)])
    se=y.std(0,ddof=1)
    assert np.isfinite(se).all() and se.min()>0
    crit=float(np.quantile(np.max(np.abs((y-r)/se),axis=1),.95))
    assert 0<crit<np.inf
    rows={}
    col=0
    for law in NAMES[2:]:
        rows[law]={}
        for base in NAMES[:2]:
            pair={}
            for metric in SCALES:
                z=float(r[0,col])
                sd=float(se[col])
                pair[metric]=dict(relative=z,se=sd,joint=[z-crit*sd,z+crit*sd],
                                  individual=np.quantile(y[:,col],[.025,.975]).tolist())
                col+=1
            rows[law][base]=pair
    assert col==8
    return dict(valid=True,draws=len(idx),seed=seed,invalid=0,family=col,critical=crit,
                names=list(NAMES),means=m[0].tolist(),products=j[0].tolist(),rows=rows)

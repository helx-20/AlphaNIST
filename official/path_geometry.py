"""A per-trajectory geometry rule, independent of risk heads and counterfactuals."""
import numpy as np

TASKS=('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')
VARIANTS=(6,14,13,8,19)
DEPTH=np.array([.020,.009,.009,.009,.013])
XY=.0025
TILT=.025


def coordinates(pose):
    """Held insertion end in the entry frame. Quaternion order x,y,z,w."""
    a=np.asarray(pose,dtype=np.float64)
    assert a.shape[-1]==7 and np.isfinite(a).all()
    x,y,z,w=np.moveaxis(a[...,3:],-1,0)
    assert np.all(np.abs(x*x+y*y+z*z+w*w-1.) < 1.e-3)
    roll=np.arctan2(2.*(w*x+y*z),1.-2.*(x*x+y*y))
    pitch=np.arcsin(np.clip(2.*(w*y-z*x),-1.,1.))
    return np.hypot(a[...,0],a[...,1]),a[...,2],np.abs(roll)+np.abs(pitch)


def classify(d,z,u,valid):
    """Batch x chronological frame. The terminal condition is kept separate."""
    assert d.shape==z.shape==u.shape==valid.shape and valid.dtype==np.bool_
    assert valid.ndim==2 and valid[:,0].all() and not (valid[:,1:] & ~valid[:,:-1]).any()
    e=np.maximum(d/XY,u/TILT)
    entered=valid & (z<=0.) & (e<1.)
    best=np.minimum.accumulate(np.where(entered,z,np.inf),axis=1)
    edge=valid & (z<=XY) & (e>=.5) & (e<2.)
    lost=valid & np.isfinite(best) & ((e>=1.) | (z>=best+XY))
    def sustained(x):
        return np.concatenate([np.zeros_like(x[:,:1]),x[:,1:]&x[:,:-1]],axis=1)
    a=sustained(edge)
    b=sustained(lost)
    flag=a | b
    first=np.where(flag.any(1),flag.argmax(1),-1)
    return a.any(1),b.any(1),entered.any(1),first


def before(policy):
    """Five real observations, never five copies of a reset observation."""
    assert policy.ndim==2 and policy.shape[1]==150
    a=policy[:,:35].reshape(-1,5,7)
    x,y,_,t=classify(*coordinates(a),np.ones(a.shape[:2],bool))
    assert np.array_equal(x|y,t>=0)
    return x|y


def episode(policy,offsets,failed):
    assert offsets[0]==0 and offsets[-1]==len(policy) and len(offsets)==len(failed)+1
    assert len(policy.shape)==2 and policy.shape[1]==150 and failed.dtype==np.bool_
    lengths=np.diff(offsets)
    assert lengths.min()>0 and lengths.max()<=375
    a=policy[:,:35].reshape(-1,5,7)
    # Every within-episode history really is a one-step shift.
    mask=np.ones(len(policy),bool)
    mask[offsets[:-1]]=False
    ix,=np.where(mask)
    assert np.array_equal(a[ix,:4],a[ix-1,1:])
    d,z,u=coordinates(a[:,-1])
    cols=np.arange(lengths.max())[None,:]
    ok=cols<lengths[:,None]
    index=np.where(ok,offsets[:-1,None]+cols,0)
    edge,lost,entered,first=classify(d[index],z[index],u[index],ok)
    bits=edge.astype(int)+2*lost+4*(entered&failed).astype(int)
    assert np.array_equal(bits%4>0,first>=0)
    return bits,entered,first,np.column_stack([s[offsets[:-1]] for s in (d,z,u)])

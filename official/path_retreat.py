"""An outcome-free retreat flag. No clock outside the current history; no forward model."""
import numpy as np
from path_geometry import XY,TILT,DEPTH,coordinates


def distance(d,z,depth):
    return np.hypot(d,z+depth), (d<=depth)&(np.abs(z)<=depth)


def first(a,valid):
    """A warning needs two consecutive retreats, both inside this history."""
    pair=a[:,1:]&a[:,:-1]&valid[:,1:]
    if not pair.shape[1]:
        return np.full(len(valid),-1,int)
    return np.where(pair.any(1),pair.argmax(1)+1,-1)


def alarm(d,z,depth,valid):
    assert valid.dtype.kind=='b' and valid.ndim==2
    assert valid.shape==d.shape==z.shape and (valid[:,0]).all()
    assert not (valid[:,1:]&~valid[:,:-1]).any()
    r,near=distance(d,z,depth)
    good=np.where(near&valid,r,np.inf)
    best=np.minimum.accumulate(good,axis=1)
    full=first(r>=best+XY,valid)
    # A five-frame warning can start no earlier than its first local observation.
    # At confirmation t the two retreat frames are t-1 and t. For t-1 to
    # qualify, a nearer frame must exist among t-4,t-3,t-2.
    x=np.pad(good,((0,0),(3,0)),constant_values=np.inf)
    local=np.minimum(x[:,:-3],np.minimum(x[:,1:-2],x[:,2:-1]))
    pair=(r[:,:-1]>=local[:,:-1]+XY)&(r[:,1:]>=np.minimum(local[:,:-1],good[:,:-1])+XY)
    pair &=valid[:,1:]
    if not pair.shape[1]:
        return full,full.copy()
    short=np.where(pair.any(1),pair.argmax(1)+1,-1)
    assert ((short<0)|((full>=0)&(full<=short))).all()
    return full,short


def before(policy,task):
    """Restrict to the same five pre-action frames that were actually recorded."""
    p=policy[:,:35].reshape(-1,5,7)
    d,z,_=coordinates(p)
    full,short=alarm(d,z,DEPTH[task,None],np.ones_like(z,dtype=bool))
    assert np.array_equal(full,short)
    return full>=0


def trajectory(policy,offsets,task):
    d,z,u=coordinates(policy[:,28:35])
    length=np.diff(offsets)
    start=offsets[:-1]
    height=z[start]
    near=(d[start]<=DEPTH[task])&(np.abs(height)<=DEPTH[task])
    aligned=(d[start]<XY)&(u[start]<TILT)&(height<=0)
    stage=np.select([near&aligned,near&(height<=0)],[0,1],default=2)
    cols=np.arange(length.max())[None,:]
    valid=cols<length[:,None]
    indices=np.where(valid,start[:,None]+cols,0)
    assert np.all(stage[height>0]==2)
    return stage,height>0,aligned,height,*alarm(d[indices],z[indices],DEPTH[task,None],valid)

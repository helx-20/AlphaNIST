"""Classify an approach by local relative pose and its last displacement."""
import numpy as np
from path_geometry import XY,TILT,DEPTH,coordinates


def danger(d,z,u,depth):
    return (d<=depth)&(np.abs(z)<=depth)&((d>=2.*XY)|(u>=2.*TILT))


def before(policy,task):
    assert policy.ndim==2 and policy.shape==(len(task),150)
    d,z,u=coordinates(policy[:,:35].reshape(-1,5,7))
    near=danger(d,z,u,DEPTH[task,None])
    crossing=(z[:,1:]<=0.)|(z[:,1:]+4.*np.diff(z,axis=1)<=0.)
    return (near[:,1:]&crossing).any(1)


def trace(policy,offsets,task):
    assert policy.shape==(offsets[-1],150) and len(offsets)==len(task)+1
    length=np.diff(offsets)
    assert length.min()>=1 and offsets[0]==0
    d,z,u=coordinates(policy[:,28:35])
    near=danger(d,z,u,np.repeat(DEPTH[task],length))
    crossing=(z<=0.)|(z+4.*np.diff(z,prepend=z[0])<=0.)
    fired=near&crossing
    fired[offsets[:-1]]=False
    first=np.minimum.reduceat(np.where(fired,np.arange(len(z)),len(z)),offsets[:-1])
    return np.where(first==len(z),-1,first-offsets[:-1])

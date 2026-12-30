"""Check actual sample points against the authored collision geometry before rounding.

The recovered cloud lies on the grid produced by 10 explicit fraction bits on the
two multiplicands of the diagonal coordinate map. Test the whole preimage of each
point, NOT an arbitrary increase to a global distance cutoff. This verifies
compatibility and need not infer which GPU operation performed rounding.
"""
from pathlib import Path
from pxr import Usd,UsdGeom,UsdPhysics
import numpy as np
from case_pads import FILES,margin


def scales(lab,name):
    stage=Usd.Stage.Open(str(lab/'Factory'/'NIST'/(name+'.usd')))
    calc=UsdGeom.XformCache(Usd.TimeCode.Default())
    data=[np.asarray(calc.GetLocalToWorldTransform(p))
          for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(data)==1
    a=data[0]
    assert np.array_equal(a,np.diag(np.diag(a))) and a[3,3]==1. and np.all(np.diag(a)>0)
    return np.diag(a)[:3]


def source_box(points,scale):
    coeff=scale.astype(np.float16).astype(float)
    assert np.all(np.isfinite(coeff)) and (coeff>=.5).all() and (coeff<4.).all()
    u=(points/(coeff*1000)).astype(np.float32)
    assert (u.view(np.uint32)%8192==0).all()
    assert (np.abs(u)<1).all() and np.isfinite(u).all()
    np.testing.assert_array_equal(u.astype(float)*coeff*1.e3,points)
    # Adjacent grid values differ by 8192 float32 ULPs at 10 explicit
    # fractional bits. At a power of two the gaps on either side differ.
    raw=np.abs(u).view(np.uint32)
    a=(np.maximum(raw,8192).astype(np.uint32)-np.uint32(8192)).view(np.float32).astype(float)
    b=(raw+np.uint32(8192)).view(np.float32).astype(float)
    prev=np.where(u<0,-b,np.where(u==0,-b,a))
    after=np.where(u<0,-a,b)
    lo=(prev+u)*scale*500.
    hi=(after+u)*scale*500.
    assert (lo<hi).all()
    return lo,hi


def check_cloud(mesh,points,scale):
    lo,hi=source_box(points,scale)
    tri=np.asarray(mesh.triangles)
    tmin=tri.min(1)
    tmax=tri.max(1)
    depths=[]
    for a,b in zip(lo,hi,strict=True):
        use=((tmax>=a)&(tmin<=b)).all(1)
        assert use.any(),(a,b)
        slack=margin(tri[use]-(a+b)/2,(b-a)/2).max()
        assert slack>0,(a,b,slack)
        depths.append(slack)
    return float(min(depths)),float(np.linalg.norm(np.maximum(hi-points,points-lo),axis=-1).max())

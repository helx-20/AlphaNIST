"""Cross sections through two common-pad intersections. The marker is on the part, inside the pad."""
import json,sys
from pathlib import Path
import torch,numpy as np,trimesh
from scipy.optimize import linprog
from case_pads import FILES,geometry,gripper,matrix,margin
from case_original import collect,SEEDS
from case_train_check import COLS


def witness(body,x,R,h):
    tri=(np.asarray(body.triangles)-x)@R
    depth=margin(tri,h)
    which=depth.argmax()
    t=tri[which]
    p=linprog([0,0,0,-1],A_ub=np.column_stack((np.vstack((t.T,-t.T)),np.ones(6))),
        b_ub=np.r_[h,h],A_eq=[[1.,1.,1.,0.]],b_eq=[1.],bounds=[(0,1)]*3+[(None,None)],method='highs')
    assert p.success
    loc=p.x[:3]@t
    np.testing.assert_allclose([depth[which],(h-np.abs(loc)).min()],-p.fun,atol=1e-8)
    return p.x[:3]@body.triangles[which],float(-p.fun)


def section(state,ge,side,angle=0.):
    arms,models=ge
    _,pads=gripper(state[None],np.array([0]),arms)
    x,r,h=pads[side]
    c,R=x[0],r[0]
    shape=[]
    evidence=[]
    for j,f in zip((59,45),FILES[0],strict=True):
        b=models[f].copy()
        b.vertices=b.vertices@matrix(state[None,j+3:j+7].astype(float))[0].T+state[j:j+3].astype(float)*1000
        shape.append(b)
        w,v=witness(b,c,R,h)
        assert v>0
        evidence.append((w,v))
    pad=trimesh.creation.box(extents=h*2)
    pad.vertices=pad.vertices@R.T+c
    shape.append(pad)
    # Each panel uses its own vertical plane through its two witnesses.
    start,end=[u[0] for u in evidence]
    origin=(start+end)/2
    tang=(end-start)
    tang[2]=0
    assert np.linalg.norm(tang)>.1
    tang/=np.linalg.norm(tang)
    normal=np.cross(tang,[0,0,1])
    project=np.stack([tang,[0,0,1]],1)
    from scipy.spatial.transform import Rotation
    r=Rotation.from_rotvec((end-start)/np.linalg.norm(end-start)*np.deg2rad(angle)).as_matrix()
    project=r@project
    normal=r@normal
    lines=[]
    for obj in shape:
        line=obj.section(plane_normal=normal,plane_origin=origin)
        loops=[(ring-origin)@project for ring in line.discrete]
        assert loops and all(np.max(np.abs(r[0]-r[-1]))<1.e-5 for r in loops)
        lines.append(loops)
    return lines,[((w-origin)@project,t) for w,t in evidence]


def read(root,lab):
    z,_=collect(root)
    g=z['slotid']
    a=z['a']
    rows=np.setdiff1d(np.unique(g),np.unique(g[(a==0).any(-1)]))
    assert len(rows)==13
    ge=geometry(lab)
    results=[]
    for rare,side in [(2,1),(6,0)]:
        i,u=divmod(int(rows[rare-1]),8192)
        b=torch.load(root/'fiveBanks'/str(SEEDS[i])/'bank.pt',weights_only=True,map_location='cpu')
        assert b['cells'][u]==5
        results.append(section(b['state'][u].numpy(),ge,side,40.))
    return results

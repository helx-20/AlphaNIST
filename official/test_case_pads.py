"""Independent triangle versus shrinking box oracle via barycentric linear programming."""
import numpy as np
from scipy.optimize import linprog
from case_pads import margin,positive,cut
import trimesh


def oracle(tri,h):
    A=np.column_stack((np.vstack((tri.T,-tri.T)),np.ones(6)))
    p=linprog([0,0,0,-1],A_ub=A,b_ub=np.r_[h,h],A_eq=[[1.,1.,1.,0.]],b_eq=[1.],
              bounds=[(0,1)]*3+[(None,None)],method='highs')
    assert p.success
    return -p.fun


def check():
    rng=np.random.default_rng(119382)
    special=np.array([[[0,0,0],[0,0,0],[0,0,0]],[[1,0,0],[1,1,0],[1,0,1]],
                      [[-2,0,0],[2,0,0],[2,0,0]],[[3,0,0],[0,3,0],[0,0,3]],
                      [[2,2,2],[2,2,-2],[2,-2,-2]],[[1,1,-1],[1,1,1],[1,1,2]]],float)
    np.testing.assert_allclose(margin(special,np.ones(3)),[1,0,1,0,-1,0],atol=1.e-12)
    t=rng.normal(size=(512,3,3))*12
    t[:64,0,0]=t[:64,1,0]=t[:64,2,0]
    t[64:96,2]=t[64:96,1]
    t[96:128,2]=(t[96:128,1]+t[96:128,0])/2
    h=np.array([8.75,7.6,8.25])
    p=np.array([oracle(a,h) for a in t])
    np.testing.assert_allclose(margin(t,h),p,atol=1.e-8,rtol=1.e-9)
    m=trimesh.creation.icosphere(subdivisions=1,radius=15.)
    from scipy.spatial.transform import Rotation
    x=rng.normal(size=(400,3))*18
    rot=Rotation.random(len(x),random_state=10).as_matrix()
    a=positive(m,x,rot,h)
    b=np.array([margin((m.triangles-z)@u,h).max() for z,u in zip(x,rot,strict=True)])
    np.testing.assert_allclose(a,np.maximum(b,0),atol=1.e-9)
    np.testing.assert_allclose(b,[cut(m,z,u,h) for z,u in zip(x,rot,strict=True)],atol=1.e-9)
    print('sat',len(special),len(t),len(a),'max error',np.max(np.abs(p-margin(t,h))))


if __name__=='__main__':
    check()

import numpy as np
from path_geometry import classify,coordinates,episode,before,XY,TILT


def test():
    d=XY*np.array([[0,.5,.5,0,0],[.5,.1,.5,0,0],[0,0,1,2,0],
                   [0,0,0,0,0],[0,2,2,2,2],[0,0,0,0,0]])
    z=np.array([[XY]*5,[0]*5,[0]*5,[-XY,-XY,0,0,0],[XY]*5,[0]*5])
    u=np.zeros_like(z)
    u[-1,:]=[0,TILT,TILT,0,0]
    ok=np.ones(d.shape,bool)
    x,y,r,k=classify(d,z,u,ok)
    assert x.tolist()==[1,0,0,0,0,1] and y.tolist()==[0,0,1,1,0,1]
    assert r.tolist()==[0,1,1,1,0,1] and k.tolist()==[2,-1,3,3,-1,2]
    ok[:,2:]=False
    assert (classify(d,z,u,ok)[-1]<0).all()
    pose=np.zeros((5,7))
    pose[:,6]=1.
    pose[0,3:]=[np.sin(.1),0,0,np.cos(.1)]
    pose[1,3:]=[0,np.sin(.2),0,np.cos(.2)]
    pose[2,3:]=[0,0,np.sin(.3),np.cos(.3)]
    np.testing.assert_allclose(coordinates(pose)[2],[.2,.4,0,0,0])
    p=np.zeros((5,150))
    p[:,:35]=np.tile(pose[-1],5)
    p[0,:35]=np.tile(pose[0],5)
    p[1,:35]=np.tile(pose[0],5)
    p[0,:35:7]=.0015
    p[0,3:35:7]=0
    p[0,6:35:7]=1
    # Three independent resets; a one-frame episode cannot raise a two-frame warning.
    args=(p,np.array([0,1,2,5]),np.array([0,0,1],bool))
    b,r,k,_=episode(*args)
    assert b.tolist()==[0,0,4] and (k<0).all()
    assert before(p[:1])[0]
    p[3,0]=1.
    try: episode(*args)
    except AssertionError: pass
    else: raise AssertionError('history shift undetected')
    print('PATH_GEOMETRY tilt, boundaries, two frames, reset, failure, corrupted history')


if __name__=='__main__':
    test()

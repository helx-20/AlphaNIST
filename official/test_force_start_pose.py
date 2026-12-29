"""Independent analytic poses, frequency boundaries, interleaved lanes and tied quartiles."""
import numpy as np
import force_start_pose as p
from return_predict import ends


def test():
    s=np.zeros((5,72),float)
    s[:,44]=s[:,58]=p.MESH
    s[:,51]=s[:,65]=1.
    c=np.arange(5)
    s[:,59:62]=[.003,.004,.015]
    d,h,u=p.xyz(s,c)
    np.testing.assert_allclose(d,.005)
    np.testing.assert_allclose(h,.015)
    np.testing.assert_array_equal(u,0)
    s[0,64:66]=[1.,0.]
    s[4,62:66]=[np.sqrt(.5),0.,0.,np.sqrt(.5)]
    d,h,u=p.xyz(s,c)
    np.testing.assert_allclose(d[0],np.hypot(.0636,.004))
    np.testing.assert_allclose(d[4],np.hypot(.003,-.011))
    np.testing.assert_allclose(u[4],np.pi/2)
    np.testing.assert_allclose(h[4],0,atol=1.e-12)
    # A common change of world basis must cancel in relative coordinates.
    s[1:3,48:52]=s[1:3,62:66]=[0,0,np.sqrt(.5),np.sqrt(.5)]
    s[1:3,59:62]=[-.004,.003,.015]
    s[1:3,45:48]+=[1.,2.,3.]
    s[1:3,59:62]+=[1.,2.,3.]
    A=p.xyz(s,c)
    for a,b in zip((d,h,u),A,strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-12)
    x=np.zeros((7,8),int)
    x[:,1]=100
    x[:,6]=[0,1,2,5,6,20,21]
    np.testing.assert_array_equal(p.past(x),[0,1,2,2,3,3,4])
    x[:,5]=1
    x[:,2:5]=4
    x[:,6:8]=3
    n=np.array([1,4,20,0,10,1,2])+1
    counts,rates=p.signal(x,n)
    np.testing.assert_allclose(rates[:,-1],2*96/(100*99))
    np.testing.assert_allclose(rates[:,2]/rates[:,0],2/(100-n))
    ids=np.arange(60)
    z=np.repeat([0.,1.,2.],20)
    a,b=p.cuts(z,ids)
    assert (a==ids[:20]).all() and (b==ids[-20:]).all()
    assert p.cuts(z/100,ids) is None and p.cuts(z,ids[:39]) is None
    q=p.clock_counts(np.array([0,1,2,5,6,7,9]),np.array([0,1,2,2,0,1,0]),np.array([1,2,2]),2,ends)
    np.testing.assert_array_equal(q,[1,1,1])
    print('START_POSE_OK')


if __name__=='__main__':
    test()

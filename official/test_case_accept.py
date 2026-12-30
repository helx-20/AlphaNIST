"""Independent exact planar examples and a grid of cross-checks for surface coverage."""
import numpy as np
from case_accept_check import fraction,area,clip


def top(a,b,z):
    return np.array([[-a,-b,z],[-a,b,z],[a,b,z],[a,-b,z]],float)


def planes():
    for a in (1.,3.,6.):
        for b in (.25,1.,3.,6.):
            for z in (-2.,-.4,0.,.5,1.,2.):
                for d in (0.,.1,.5):
                    p=top(a,b,z)
                    h=np.array([2.,2.5,1.])
                    np.testing.assert_allclose(area(p),4*a*b)
                    expect=4*min(a,h[0]-d)*min(b,h[1]-d)*(abs(z)<h[2]-d)
                    for axis in range(3):
                        q=np.roll(p,axis,axis=1)
                        for poly in (q,q[::-1]):
                            faces=poly[[[0,1,2],[2,3,0]]]
                            got=fraction(faces,np.roll(h,axis),d)
                            np.testing.assert_allclose(got,expect,atol=1.e-10)
    print('orthogonal crossings',3*4*6*3*3*2)


def additivity():
    rg=np.random.default_rng(76315119)
    for _ in range(300):
        t=rg.normal(size=(3,3))
        n=rg.normal(size=3)
        d=rg.normal()
        np.testing.assert_allclose(area(clip(t,n,d))+area(clip(t,-n,-d)),area(t),atol=1.e-10)
    print('area partition',300)


if __name__=='__main__':
    planes()
    additivity()

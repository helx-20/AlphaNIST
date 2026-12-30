from timeout_audit import scan,spread,CUTS
from case_original import win
import numpy as np


def invalid(p):
    try:
        scan(p)
    except AssertionError:
        return
    raise ValueError('invalid time-out passed')


def main():
    p=np.zeros((375,21),np.float32)
    p[:,2]=.001
    p[:,7]=50.
    p[:275,8]=.002
    p[275:,9]=.011
    p[274,12]=1.
    p[275,13]=.02
    p[276,18]=.012
    p[375-25,13]=.0004
    a=scan(p)
    assert not win(np.asarray([0,p[0,2],0]))
    assert a['min_goal']==1 and a['near']==1 and a['peak']==50
    assert list(a['100']['near'])==[0,100,100,100]
    assert list(a['375']['near'])==[275,375,375,375]
    for j,h in [(25,.4),(100,20.),(200,1000.),(375,1000.)]:
        np.testing.assert_allclose(a[str(j)]['motion'],h)
    np.testing.assert_allclose(a['100']['arm'],12.)
    assert a['25']['arm']==0.
    assert spread(np.array([[0,0,0],[3,4,0],[0,0,0]]))==5.
    for col,x in [(2,-1.),(6,np.nan),(7,-.01),(7,50.01),(4,1.)]:
        z=p.copy()
        z[374,col]=x
        invalid(z)
    invalid(p[:-1])
    invalid(p.astype(float))
    for col,u in [(0,.0025),(2,.001),(3,.025)]:
        r=np.zeros_like(p)
        r[:,col]=u
        if col==3:r[:,5]=u
        assert scan(r)['min_goal']==1
        r[374,col]*=.99
        if col==3:r[374,5]=r[374,3]
        invalid(r)
    print('Strict success and safety edges, endpoints and return paths passed')


if __name__=='__main__':
    main()

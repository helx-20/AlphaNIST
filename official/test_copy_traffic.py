"""A split, a return to the parent's physical lane, and a rollout boundary."""
import numpy as np
from copy_traffic import physical,rollout_mass


def test():
    # Lane 1 resets at step one. Lane 0 copies into it. The first original
    # terminates at step two. Its descendant on lane 1 copies back to lane 0.
    ends=np.array([[1,1,1,1,1,0,0],[2,0,0,2,1,0,0],
                   [6,0,0,4,1,1,1],[7,0,0,4,0,0,0]],dtype=np.int32)
    gaps=np.array([[4,0,1],[3,1,0]],dtype=np.int32)
    i,j,c,n=physical(ends,gaps,2,4)
    assert i.tolist()==[1,2,0,3] and j.tolist()==[0,4,1,3]
    assert c.tolist()==[False,True,False,True] and n.tolist()==[2,2,1,3]
    for h in (gaps[:1],np.array([[4,0,1],[2,1,0]])):
        try:
            physical(ends,h,2,4)
        except AssertionError:
            pass
        else:
            raise AssertionError("missing or displaced copy accepted")
    # Unit mass for lane 0. Lane 1 goes from 1 to 1/2 halfway through
    # the first rollout. The same segment extends across the boundary.
    times=tuple(map(np.array,[[0,0,16],[64,16,64],[0,1,1],[0,0,0],[1,1,2]]))
    cap=np.zeros((64,5,3),np.int32)
    cap[0,0,0]=2
    mass=np.r_[np.full(16,2.),np.full(48,1.5)]
    w=rollout_mass(times,cap,np.zeros(1,np.int32),mass,2,64)
    np.testing.assert_allclose(w,[32*64/56+32*64/48,16*64/56,8*64/56+16*64/48])
    print('COPY_TRAFFIC_OK')


if __name__=='__main__':
    test()

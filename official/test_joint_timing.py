"""Check action boundaries, simultaneous contact, and exact deletion of repeated slots."""
import numpy as np
from joint_timing import timing,leave_one_slot


def test():
    flags=np.zeros((2,6,5),int)
    flags[0,:,1]=1
    flags[0,2,3]=1
    flags[1,:2,0]=1
    flags[1,2:5,3]=1
    flags[1,5,4]=1
    age=np.array([[1,2,5,6,32,33],[350,351,33,4,5,375]])
    slots=np.array([[1,1,3,6,6,8],[0,2,2,2,4,7]])
    y=np.zeros_like(age)
    y[1,2:5]=1
    z=timing(flags,age,slots,y)
    assert z['safety']==dict(episodes=8,by_action=[1,2,2,2,1],slots=6,max_per_slot=2)
    assert z['with_contact']['episodes']==6 and z['timeout']['episodes']==1
    assert z['all_failed']['by_action']==[1,2,2,2,2]
    bad=age.copy()
    bad[1,-1]=374
    try:
        timing(flags,bad,slots,y)
    except AssertionError:
        pass
    else:
        raise AssertionError('Wrong timeout accepted')
    d=np.array([[1,1,0,0,-1,1],[0,-1,-1,1,0,0]])
    a=leave_one_slot(d,slots)
    exact=[100*np.mean([row[ix!=removed].mean() for row,ix in zip(d,slots,strict=True)])
           for removed in np.unique(slots)]
    np.testing.assert_allclose([a['min_pp'],a['max_pp']],[min(exact),max(exact)],atol=1e-12)
    assert a['slots']==8 and a['pp']==100*d.mean()


if __name__=='__main__':
    test()
    print('PASS')

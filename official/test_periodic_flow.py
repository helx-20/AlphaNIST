"""Check both extremal bounds against enumeration and the branch balance."""
from itertools import product
import numpy as np
from periodic_flow import account,bound,summarize


def reject(f,*a):
    try:
        f(*a)
    except AssertionError:
        return
    raise AssertionError('impossible flow accepted')


def test_flow():
    # Three cuts in one task plus two live branches on slot zero, one
    # live retained path on slot one, and one remaining ordinary lane.
    draws=np.array([4,10,6])
    first=np.array([2,0,0])
    extra=np.array([3,0,0])
    done=np.array([[3,0,0],[2,1,2],[0,6,2]])
    children,unknown=account(draws,done,first,extra,4)
    np.testing.assert_array_equal(children,[2,0,0])
    np.testing.assert_array_equal(unknown,[0,3,2])
    reject(account,draws,done,first,extra,3)
    reject(account,draws,done,first,np.array([0,0,3]),4)


def test_bounds():
    unknown=np.zeros((7,5),int)
    unknown[:3,0]=[2,3,1]
    extra=np.zeros_like(unknown)
    for copies in range(7):
        extra[0,0]=copies
        lo,hi=bound(unknown,extra)
        valid=np.array([v for v in product(range(3),range(4),range(2)) if sum(v)==copies])
        np.testing.assert_array_equal(valid.min(0),lo[:3,0])
        np.testing.assert_array_equal(valid.max(0),hi[:3,0])
        assert not np.any(lo[:,1:]) and not np.any(hi[:,1:])
        z=0*extra
        result=summarize(dict(extra=extra,issued=unknown,split_roots=z,failures=z,
                              safety=z,cut_min=lo,cut_max=hi))
        row=result['all_cells']
        assert row['cut_min']==row['cut_max']==copies
    extra[0,1]=1
    reject(bound,unknown,extra)


if __name__=='__main__':
    test_flow()
    test_bounds()
    print('PERIODIC_FLOW_OK')

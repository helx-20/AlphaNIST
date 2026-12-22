"""Nested updates, right censoring, local clocks and same-batch reset cuts."""
import numpy as np
from score_prefix import restore,measure,summary,roots


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('Bad rollout accepted')


def check():
    n=4
    offset=96
    def key(t,j):return (offset+t)*n+j
    def fork(t,j,b):
        return [offset+t,j,0,2,2,2,2,1,b]
    # Original (lane 2) splits at action indices 31, 32, 34 and 36.
    # The first future batch cannot change the bootstrap at index 31.
    e=np.array([fork(31,2,1),fork(32,2,2),fork(34,2,4),fork(36,2,8)])
    d=np.array([[key(t,0),0,2] for t in (31,32,34,36)])
    z=np.array([[key(t,0),0,0,1,1,0,0] for t in (30,31,33,35)]+[[key(28,2),0,0,1,1,0,0]])
    a=np.zeros((2,32,n))
    a[0,31,0]=2.
    a[1,[0,2,4],0]=[100.,4.,8.]
    diff,mask,inc=restore(a,e,d,z,offset,.5)
    expected=np.zeros_like(a)
    expected[0,29:31,2]=[-.25,-.5]
    expected[1,:4,2]=[-.75,-1.5,-1.,-2.]
    np.testing.assert_array_equal(diff,expected)
    np.testing.assert_array_equal(mask,expected!=0)
    np.testing.assert_array_equal(inc,[1.,2.,4.])
    d2=d.copy()
    d2[1,2]=1
    reject(restore,a,e,d2,z,offset,.5)
    reject(restore,a,e,d,z[:-2],offset,.5)
    row=summary([measure(a,np.ones_like(a),diff,mask,inc)])
    assert row['events']==3 and row['prefix_share']==row['prefix_coefficient_share']==6/256
    zero=restore(a,e[:0],d[:0],z,offset,.5)
    quiet=summary([measure(a,np.ones_like(a),*zero)])
    assert quiet['standardized_relative_rms']==quiet['prefix_share']==0
    # One pending sibling vetoes a classification, even if both outcomes are known.
    def leaf(i,k,ok,bad):
        return [0,i,0,k,ok,bad,bad]
    m=np.array([leaf(1,1,1,1),leaf(3,2,1,0),leaf(3,2,1,1),
                leaf(4,2,1,1),leaf(4,4,1,0),leaf(4,4,0,0)])
    u=roots(m)
    assert u['single']['failure_only']==1 and u['branched']['complete']==1
    assert u['branched']['censored']==1 and u['branched']['mixed']==1
    assert u['two']['mixed']==1 and u['three_to_eight']['mixed']==0
    reject(roots,m[:-1])


if __name__=='__main__':
    check()
    print('SCORE_PREFIX_OK')

"""Test repeated failures, boundaries and shared slots across ranks."""
from copy import deepcopy

import numpy as np

from refresh_coverage import N, TICKS, agree, compare, multiplicity, panel


def rejects(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("missing rejection")


def test():
    j=32*1000
    # Two ranks share local opening 1 but have different global slot and root identities.
    r=(TICKS+1)*N
    root=(j-1)*N+1
    a=np.array([
        [j-1,root,1,1,.25,.25,0],
        [j,root,1,1,.5,.5,0],
        [j+1,root,1,1,.25,.25,0],
        [j+1,j*N+1+r,8193,1,1,1,1],
        [j+2,(j-347)*N+2,1,0,1,1,1],
        [j+2,j*N+3,1,1,1,1,1],
        [j*3,j*3*N+6,5,1,1,1,1]],dtype=float)
    a[:,0]*=N
    a[5,0]+=1
    tick=a[:,0]//N
    born=(a[:,1]//N)%(TICKS+1)
    v=panel(a,np.array([1,1,1,3,1,1,1]),tick,born,1000,3000)
    w=v['coefficients']['safety']
    assert w['events']==4 and w['slots']==2 and w['roots']==3 and abs(w['root_ess']-2.75**2/2.5625)<1.e-12
    assert v['safety']==dict(one_to_four=[2,1,0,0],starts=3,extra=1)
    assert v['safety_started_earlier']==2 and v['safety_started_here']['starts']==2
    assert v['by_task'][1]==dict(task=1,events=3,roots=2,slots=1,extra=1)
    assert compare(v,v)['events']==0
    q=deepcopy(v)
    q['safety']['extra']+=1
    rejects(lambda:compare(v,q))
    rejects(lambda:multiplicity(np.repeat(a[:1],5,axis=0)))
    rejects(lambda:agree(dict(a=1.0),dict(a=2.0)))
    print('REFRESH_COVERAGE_OK')


if __name__=='__main__':
    test()

"""Counterexamples for root multiplicity, fraction of failed mass and ancestry."""
import numpy as np
from global_siblings import groups,included


def mismatch(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise RuntimeError('Accepted impossible branch record')


def test():
    a=np.array
    roots=a([7,12,7,11,7,10,12])
    slots=a([33,33,33,15,33,13,33])
    units=a([3,3,3,6,6,3,6])
    safety=a([1,0,0,0,1,1,0])
    values=groups(roots,slots,units,safety)
    assert [x.tolist() for x in values]==[[7,10,11,12],[33,13,15,33],[4,1,2,3],[3,1,1,2],[2,1,0,0]]
    changed=slots.copy()
    changed[2]+=1
    mismatch(groups,roots,changed,units,safety)
    for q in (6,12,16,1):
        wrong=units.copy()
        wrong[0]=q
        mismatch(groups,roots,slots,wrong,safety)
    # A single reset must not cover two first forks with identical birth time and slot.
    included(a([1,5,4,5,10]),a([5,1,5]))
    mismatch(included,a([1,5,4,10]),a([5,1,5]))
    mismatch(included,a([1,5,4,5,10]),a([5,2,5]))
    included(a([5]),a([],dtype=np.int64))


if __name__=='__main__':
    test()
    print('Complete split-root mass and reset multiplicities checked.')

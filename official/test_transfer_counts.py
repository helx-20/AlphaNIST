"""Compare the compressed projection to an explicit table of episodes."""
import numpy as np

from slot_projection import moments
from transfer_counts import transport


def run():
    lengths=np.array([2,1,3,2,2,4,3,2,3,4])
    who=np.array([1,0,0,0,0,2,2,1,2,0])
    fail=np.array([0,1,1,0,1,1,1,0,0,1])
    outcomes=np.stack([fail,1-fail],axis=1)
    steps=np.bincount(who,weights=lengths)
    n=np.bincount(who)
    aggregate=np.stack([np.bincount(who,weights=a) for a in outcomes.T],axis=1)
    rates=np.array([[1.,1.,1.],[.75,1.,1.5],[1.,.5,1.5]])
    exact=moments(rates[:,who],lengths,outcomes)
    compressed=transport(rates,steps,n,aggregate)
    for k in exact:
        np.testing.assert_allclose(exact[k],compressed[k],rtol=1.e-13)
    more=steps.copy()
    more[1]+=7
    amended=transport(rates,more,n,aggregate)
    assert (amended['raw']<compressed['raw']).all()
    for broken in (rates*.1,rates[::-1],rates[:,:2]):
        try:
            transport(broken,steps,n,aggregate)
        except AssertionError:
            pass
        else:
            raise AssertionError('invalid probabilities')
    print('TRANSFER_COUNTS_OK')


if __name__=='__main__':
    run()

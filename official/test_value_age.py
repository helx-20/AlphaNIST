"""Match only across distinct slots, within task, with reusable donor rows."""
import json
import numpy as np
from value_age import TASKS,contrast


def mock(q,t,s,fail,timeout):
    return tuple(np.array(x,dtype=tp) for x,tp in zip(
        (q,t,s,fail,timeout),(float,int,int,bool,bool),strict=True))


def test():
    # For the first late row only the two second-slot records match. For
    # the second late row all three distinct donor rows contribute.
    # A different task and a distant score never contribute.
    a=mock([0.,.25,.25,.25,.25],[0,0,0,0,1],[6,1,2,2,1],[1,1,1,0,1],[1,1,0,0,1])
    b=mock([.25,.375,.25,.75],[0,0,1,0],[1,7,1,9],[1,1,0,1],[1,0,0,1])
    z=contrast(a,b,.125)
    json.dumps(z,allow_nan=False)
    assert z['tasks'][TASKS[1]]==dict(available=1,matched=0,donors=0)
    r=z['all']
    assert (r['available'],r['matched'],r['donors'])==(4,2,3)
    assert r['median_donors']==2.5
    np.testing.assert_allclose(r['max_donor_share'],5/12)
    np.testing.assert_allclose(r['risk']['delta_pp'],6.25)
    np.testing.assert_allclose(r['through_350']['early'],7/12)
    np.testing.assert_allclose(r['through_375']['early'],1/6)
    np.testing.assert_allclose(r['through_350']['late'],1.)
    np.testing.assert_allclose(r['through_375']['late'],.5)
    # Compare sorted lookup against direct enumeration.
    rng=np.random.default_rng(34)
    def sample(n):
        y=rng.random(n)<.3
        return (rng.uniform(-.08,1.1,n),rng.integers(0,5,n),rng.integers(0,40,n),
                y,y&(rng.random(n)<.8))
    a=sample(400)
    b=sample(113)
    for width in (.00001,.005,.01,.025):
        z=contrast(a,b,width)['all']
        pairs=[]
        for x,t,s,c,d in zip(*b,strict=True):
            take=(np.abs(a[0]-x)<=width)&(a[1]==t)&(a[2]!=s)
            if take.any():
                pairs.append([[a[j][take].mean() for j in (0,3,4)],[x,c,d]])
        assert len(pairs)==z['matched']
        if pairs:
            mean=np.asarray(pairs).mean(axis=0)
            for j,key in enumerate(('risk','through_350','through_375')):
                np.testing.assert_allclose([z[key]['early'],z[key]['late']],mean[:,j])
    print('VALUE_AGE_OK')


if __name__=='__main__':
    test()

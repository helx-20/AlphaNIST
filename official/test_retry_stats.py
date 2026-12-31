"""Brute-force anchors and matching; exclude own outcome even when only one slot was drawn."""
import numpy as np
from retry_stats import separate,bins,estimate,effects,joint


def reference(group,trial,unit,strata):
    b=np.bincount(unit)[unit]>1
    src=b&(group==1)
    def one(i):
        j=b&(group==2)&(strata==strata[i])
        return trial[j].mean(0)
    ctrl=np.array([one(i) for i in np.flatnonzero(src)]).mean(0)
    mean=trial[src].mean(0)
    return mean,ctrl,mean-ctrl


def main():
    s=np.random.default_rng(127)
    unit=np.repeat(np.arange(540),s.integers(1,8,540))
    s.shuffle(unit)
    g=unit%5
    values=s.random(len(unit))
    strata=bins(values,unit,g)
    for i in np.unique(unit):
        assert len(np.unique(strata[unit==i]))==1
    assert (strata//10==g).all()
    z=s.integers(0,2,(len(unit),5)).astype(float)
    b,r=separate(z,unit)
    for i,k in enumerate(unit):
        j=np.flatnonzero((unit==k)&(np.arange(len(unit))!=i))
        assert b[i]==bool(len(j))
        np.testing.assert_allclose(r[i],z[j].mean(0) if len(j) else 0.)
    source=s.integers(-1,3,len(unit))
    t=joint(source,r,b,unit,g,200,618)
    assert len(t['intervals'])==10 and t['critical']>1
    v=reference(source,r,unit,g)
    for i,k in enumerate(['transient','reference','difference']):
        np.testing.assert_allclose(t['matched'][k],v[i],atol=1.e-14)
    # No leakage from the other representation of a singleton anchor.
    r[~b]=1-r[~b]
    t2=joint(source,r,b,unit,g,200,618)
    np.testing.assert_array_equal(t2['raw'],t['raw'])
    assert t['intervals']==t2['intervals']
    table=np.ones((2,2,3,6))
    table[0,1,2,0]=0
    try:
        estimate(table)
    except AssertionError:
        pass
    else:
        raise AssertionError('missing control was silently treated as clear')
    # Unequal numbers of transient anchors across bins.
    table[0,1,2,0]=1
    table[0,0,1,0]=3
    table[0,1,2,1:]=0
    f=effects(table)
    assert np.isclose(f['same_lift'][0],.5-.75)
    print('OK, exact leave-one-out, 540 starts, 10 contrasts, shared strata')


if __name__=='__main__':
    main()

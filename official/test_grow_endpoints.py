"""Endpoint interval arithmetic on synthetic clusters. No simulator or policy is involved."""
import numpy as np
from grow_endpoints import pairs,intervals
from search_scoring import contrasts


def test():
    rows=list(pairs())
    assert len(rows)==6 and len(set(a for a,b,c,d in rows))==6
    assert rows[0][2:]==('growplain65','flowplain59')
    assert rows[1][2:]==('growtree65','flowtree59')
    assert rows[2][2:]==('growplain64','flowplain58')
    assert rows[5][2:]==('growtree65','growtree64')
    rng=np.random.default_rng(208)
    slots=rng.integers(0,350,size=(5,5,4096))
    d=rng.integers(-1,2,size=(*slots.shape,6),dtype=np.int8)
    d[...,0]=0
    d[...,1]=1
    d[...,5]=-d[...,3]
    values,ci,r=intervals(d,slots,100)
    baseline=contrasts(d,slots,list(range(6)),100)
    for i in range(6):
        np.testing.assert_allclose(ci[i],baseline[i]['macro']['interval'],rtol=0,atol=1.e-10)
        assert abs(values[i]-baseline[i]['macro']['pp'])<1.e-10
    np.testing.assert_allclose(ci[5],-ci[3,::-1],rtol=0,atol=1.e-10)
    assert r['2']==0 and r['6']>0


if __name__=='__main__':
    test()
    print('Matched endpoint bands and shared resampling OK')

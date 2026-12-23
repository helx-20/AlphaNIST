import numpy as np
from relative_change import assess,transitions


def test():
    rng=np.random.default_rng(903)
    slots=rng.integers(0,12,(5,5,32))
    y=np.zeros((3,2,3,*slots.shape),int)
    y[0,:,1]=1
    y[1,:,0]=2
    y[2,0,1]=2
    r=assess(y,slots,['a','b'],100)
    assert r['comparisons']==4 and r['radius']<1.e-10
    entry=r['rows']['a']
    assert entry['average']==[-800,800,-400]
    first,second=entry['changes']
    assert first['net']==[1600,1600] and first['pp']==200
    assert first['fewer_safety']==[800,800] and first['fewer_timeouts']==[800,800]
    assert second['net']==[-1600,-800] and second['pp']==-150
    one=assess(y[:,:,:2],slots,['a'],100)
    assert one['comparisons']==2 and one['rows']['a']==entry
    z=rng.integers(0,3,y.shape)
    a=assess(z,slots,['a','b'],100)
    b=assess(z[::-1],slots,['a','b'],100)
    assert abs(a['radius']-b['radius'])<1.e-10
    for m in ['a','b']:
        for p,q in zip(a['rows'][m]['changes'],reversed(b['rows'][m]['changes']),strict=True):
            assert p['average']==-q['average']
            np.testing.assert_allclose(p['individual'],-np.array(q['individual'])[::-1])
    tied=assess(np.repeat(z[:1],3,axis=0),slots,['a','b'],100)
    assert tied['radius']==0
    y[0]=3
    try:
        transitions(y)
    except AssertionError:
        pass
    else:
        raise AssertionError()


if __name__=='__main__':
    test()
    print('identical timepoints, paired changes and sign checks passed')

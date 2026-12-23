import numpy as np

from blend_slots import count_by_slot,compare


def test():
    # Same root with two safety failures. A second root ends in a timeout.
    r=np.array([[10,1,3,1,.5,.3,0],[11,1,3,1,.5,.6,2],
                [13,2,0,0,1.,.7,1],[14,4,0,1,2.,1.4,1]])
    slots=np.arange(4)
    a=count_by_slot(r,slots)
    assert list(a['safety'])==[1,0,0,2] and list(a['roots'])==[1,0,0,1]
    np.testing.assert_allclose(a['mass'],[1.4,0,0,.9])
    b=count_by_slot(r[:0],slots)
    for d in [a,b]:
        d.update(steps=np.ones(4,dtype=int)*64,done=np.full(4,3),timeout=np.zeros(4,dtype=int))
    t=compare(b,a,limits=(1,3,4))
    assert t['control']['top'][0]['change']['safety']==1
    assert t['control']['top'][0]['net_safety_tie_bounds']==[0,2]
    assert t['control']['top'][-1]['net_safety_tie_bounds']==[3,3]
    assert t['method']['top'][0]['change']['safety']==2
    assert t['method']['top'][-1]['change']==t['all_slots']['change']
    assert [x['index'] for x in t['method']['leading']]==[3,0,1]
    bad=r.copy()
    bad[1,2]=1
    try:
        count_by_slot(bad,slots)
    except AssertionError:
        pass
    else:
        raise AssertionError('a single draw has two different initial slots')


if __name__=='__main__':
    test()
    print('BLEND_SLOTS_OK')

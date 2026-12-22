import numpy as np
from timing_units import reduce_frames
from timing_diagnostic import ranks


def test_group():
    n = 1200
    age = np.tile([0,1,2],n)
    left = 3-age
    risk = np.repeat(np.arange(n)<3,3)
    task = np.zeros(3*n,dtype=np.int64)
    raw = np.zeros((3*n,2))
    raw[:9,0] = [.99,.8,.9,.99,.6,.7,.99,.4,.5]
    raw[:9,1] = [.1,.1,.1,.1,.6,.6,.1,.95,.95]
    active = age>0
    table = ranks(risk[active],left[active],raw[active],task[active])
    z = reduce_frames(task,risk,left,age,raw,raw,[table,table])
    assert z['safety']==3 and z['episodes']==1200
    row = z['groups']['0.0025']['raw_safety']
    assert row['starts']==row['both']==3 and row['frames']==6
    assert not row['gained'] and not row['lost']
    table['0.01']['product']['within8'] += 1
    try:
        reduce_frames(task,risk,left,age,raw,raw,[table,table])
    except AssertionError:
        return
    raise AssertionError('mismatched reference accepted')


if __name__=='__main__':
    test_group()
    print('TIMING_UNITS_OK')

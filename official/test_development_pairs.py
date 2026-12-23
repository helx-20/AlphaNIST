import numpy as np
from development_pairs import estimate,specification


if __name__=='__main__':
    ids=np.broadcast_to(np.arange(24)//3,(5,5,24)).copy()
    full=np.ones_like(ids,dtype=np.uint8)
    zero=np.zeros_like(full)
    data=dict(ordinary=full,bandtotal=zero,bytask=zero,nested=full,halftask=zero)
    spec=specification(True)
    out=estimate(data,ids,spec,reps=100)
    ix=out['interaction']
    assert ix['net']==1200 and ix['by_task']==ix['by_bank']==[240]*5
    assert ix['macro']==dict(pp=200.,interval=[200.,200.])
    assert 'won' not in ix
    assert out['halftask_minus_nested']['lost']==600
    assert out['halftask_minus_nested']['macro']['interval']==[-100.,-100.]
    for key in data:
        data[key]=1-data[key]
    assert estimate(data,ids,spec,100)['interaction']['net']==-1200
    data['bytask']=((ids+1)%2).astype(np.uint8)
    a=estimate(data,ids,spec,100)
    assert a['bandtotal_minus_bytask']==estimate(data,ids,specification(False),100)['bandtotal_minus_bytask']
    try:
        estimate(data,ids,dict(wrong=dict(nested=1,halftask=1)),100)
    except AssertionError:
        pass
    else:
        raise AssertionError('not a contrast')
    print('DEVELOPMENT_PAIRS_OK')

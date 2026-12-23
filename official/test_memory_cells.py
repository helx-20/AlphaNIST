"""Cell labels, aggregation, matched sampling and a final reset boundary."""
from copy import deepcopy

import numpy as np

from memory_cells import expose,N,CELLS
from tag_contribution import resample


def test_evaluation():
    # Two tasks reuse the same numeric slots on two distinct banks.
    # Identical slot IDs in separate banks or tasks must be sampled separately.
    ix=np.broadcast_to(np.array([0,0,0,1]),(2,5,4)).copy()
    tags=np.zeros_like(ix)
    tags[:,0,:]=6
    tags[:,1,:]=1
    y=np.zeros((*ix.shape,2),np.int8)
    y[:,:,3,0]=1
    y[:,0,:,1]=1
    y[:,1,:,1]=-1
    raw=resample(y,ix,tags,200,by_cell=True)
    tag=resample(y,ix,tags,200)
    assert len(raw['rows'])==35
    v=raw['rows'][30]
    assert v['key']==30 and v['trials']==16 and v['net']==[2,8]
    assert v['contribution']['pp']==12.5
    assert raw['rows'][6]['net']==[2,-8]
    assert raw['rows'][0]['trials']==0 and raw['rows'][0]['net']==[0,0]
    assert raw['rows'][6]['contribution']['pp']==-7.5
    assert raw['full']==tag['full']
    assert raw['radius975']>=raw['radius']>0
    assert sum(x['trials'] for x in raw['rows'])==80
    # Independent reference by direct averaging of every sampled cluster.
    rng=np.random.default_rng(7341)
    direct=np.zeros((200,35))
    for b in range(2):
        for t in range(5):
            for i in range(0,200,100):
                idx=rng.integers(0,2,(100,2))
                weights=idx.sum(1)
                value=weights/(6-2*weights)
                value=(value+y[b,t,0,1])/2
                direct[i:i+100,5*tags[b,t,0]+t]+=10*value
    delta=np.abs(direct-[x['contribution']['pp'] for x in raw['rows']]).max(1)
    for q,k in [(95,'radius'),(97.5,'radius975')]:
        np.testing.assert_allclose(np.percentile(delta,q),raw[k])
    y[...,1]=-y[...,0]
    result=resample(y,ix,tags,200,by_cell=True)
    assert result['radius']==0 and result['full']['interval']==[0,0]
    tags[0,0,0]=0
    try:
        resample(y,ix,tags,200,by_cell=True)
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted two start types for one slot')


def test_issuance():
    one=dict(steps=0,issued=0,roots=0,failed=0,safety=0,early=0,timeout=0,done=0,
             mass=0.,ess=0.)
    rows=[deepcopy(one) for _ in range(CELLS)]
    rows[6].update(steps=2*N*32*1000,issued=2*N+99,done=99)
    a=dict(all=deepcopy(rows[6]),cells=rows)
    assert expose(a)[6]['draw_share']==1 and expose(a)[0]['step_share']==0
    a['all']['issued']-=1
    a['cells'][6]['issued']-=1
    try:
        expose(a)
    except AssertionError:
        return
    raise AssertionError('unaccounted final lane')


if __name__=='__main__':
    test_evaluation()
    test_issuance()
    print('MEMORY_CELLS_OK')

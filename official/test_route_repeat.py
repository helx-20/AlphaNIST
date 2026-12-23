from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch

from route_repeat import CONFIRM,OLD,arguments,compare_frames,directory,estimate,lane_hash,verify_early


def test_frames():
    n=4
    data=torch.arange(32,dtype=torch.float32).reshape(n,8)
    a0=dict(policy=lane_hash(data),perception=lane_hash(data+1),pick=torch.zeros(n,dtype=torch.bool),
            action=data.clone())
    a=dict(rng=torch.zeros(375,2,12,dtype=torch.uint8),frames=[a0,deepcopy(a0)],
           keep=torch.tensor([True,True,True,False]),length=torch.tensor([3,3,1,1]))
    a['rng'][:,1,:]=1
    b=deepcopy(a)
    b['frames'][0]['pick'][1]=True
    b['frames'][0]['action'][1,3]=-2
    b['frames'][1]['perception'][0,0]^=1
    b['frames'][1]['policy'][1,0]^=1
    b['rng'][3:,:,0]=10
    k=compare_frames(a,b)
    assert k['rng_equal']==3
    first,next_step=k['frames']
    assert (first['keep'],first['same_choice'],first['old_identical_first'])==(3,2,2)
    assert next_step['keep']==2 and next_step['old_identical_first']==1
    assert next_step['after_same_first_diff_policy']==0 and next_step['after_same_first_diff_input']==1
    assert next_step['after_same_first_diff_perception']==1
    b['frames'][0]['action'][0,0]+=1
    assert compare_frames(a,b)['frames'][1]['old_identical_first']==0
    assert torch.equal(lane_hash(data),lane_hash(data.double().float()))
    assert not torch.equal(lane_hash(data),lane_hash(data+1))


def test_combined():
    slot=np.array([0,0,1,1,1,2])
    # Pair gains and losses cancel at the identical slot and hence on every resample.
    z=np.array([[1,0,0,1],[0,1,0,0],[0,1,1,0],[1,0,0,1],[0,0,0,0],[0,0,0,0]],np.int8)
    # On slot 0 the first pair has no net difference. Remove the unmatched second loss.
    z[0,3]=0
    cells=[[(slot,z) for _ in range(5)] for _ in range(2)]
    a=estimate(cells,300)
    assert a['slots']==30 and abs(a['average']['pp'])<1.e-9
    assert max(abs(x) for x in a['average']['interval'])<1.e-9
    z[2,1]=0
    b=estimate(cells,300)
    assert abs(b['first']['pp']-100/6)<1.e-9 and abs(b['average']['pp']-100/12)<1.e-9
    assert abs(b['second']['pp'])<1.e-9 and b['average']['interval'][1]>b['average']['pp']
    z[0,0]=-1
    assert not np.allclose(estimate(cells,300)['rates'],b['rates'])


def test_second_choice():
    n=6
    row=dict(keep=torch.tensor([True,True,True,True,True,False]),length=torch.tensor([3,2,2,4,1,2]))
    def frame(pick):
        return dict(pick=torch.tensor(pick,dtype=torch.bool),action=torch.ones(n,8),
                    policy=torch.zeros(n,32,dtype=torch.uint8),perception=torch.zeros(n,32,dtype=torch.uint8))
    row['frames']=[frame([0,0,1,1,1,0]),frame([0,1,0,1,0,1])]
    idx=np.arange(5)
    trace=dict(actions=np.array([3,2,2,4,1]),initial_new=np.array([0,0,1,1,1]),
               first_new=np.array([3,2,1,1,1]),first_old_return=np.array([0,0,2,3,0]))
    verify_early(row,idx,trace)
    for i in range(n):
        q=deepcopy(row)
        q['frames'][1]['pick'][i].logical_not_()
        rejected=False
        try:
            verify_early(q,idx,trace)
        except AssertionError:
            rejected=True
        assert rejected==(i<4)


def test_guard():
    name='flowtree59'
    assert arguments(name,OLD,.35,CONFIRM[0],0)==(OLD,'step',1.,CONFIRM[0])
    assert arguments(name,name,.35,CONFIRM[1],1)==(name,'step',.35,CONFIRM[1])
    with TemporaryDirectory() as d:
        r=Path(d)
        f=directory(r,name)
        assert f(r,OLD,'step',1.,CONFIRM[0]).is_relative_to(r/'confirm64'/name)
        for wrong in (lambda:arguments(name,name,.35,CONFIRM[0],1),lambda:arguments(name,name,.35,8741,0),
                      lambda:f(r,OLD,'start',1.,CONFIRM[0]),lambda:f(r,name,'step',1.,CONFIRM[0]),
                      lambda:f(r,OLD,'step',.35,CONFIRM[0])):
            try:
                wrong()
            except AssertionError:
                continue
            raise ValueError('wrong card or split accepted')


if __name__=='__main__':
    test_frames()
    test_combined()
    test_guard()
    test_second_choice()
    print('Same-card confirmation repeat tests passed.')

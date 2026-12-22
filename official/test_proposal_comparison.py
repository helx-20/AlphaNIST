"""Checks the contrasts and cause accounting with repeated slots."""
import numpy as np

from proposal_comparison import paired,SLATE


def run():
    ids=np.tile(np.arange(4096)%1024,(5,1))
    states=np.zeros((5,4096),dtype=np.uint8)
    states[:,0]=1
    states[:,1]=2
    def encode(s):
        return np.eye(3,dtype=np.uint8)[s]
    ref=encode(states)
    variants=dict.fromkeys(SLATE,ref)
    test=states.copy()
    test[0,0]=0
    test[0,1]=1
    test[-1,2:6]=2
    variants['long']=encode(test)
    d=paired(ref,variants,ids,reps=200)
    for k in SLATE[:-1]:
        assert d[k]['won']==d[k]['lost']==d[k]['net']==0
        assert d[k]['macro']['interval']==[0.,0.]
    r=d['long']
    assert (r['won'],r['lost'],r['net'])==(1,4,-3)
    assert r['net_by_task']==[1,0,0,0,-4]
    assert r['safety_change']==[0]*5
    assert r['timeout_change']==[-1,0,0,0,4]
    assert r['macro']['pp']==-300/20480
    for bad in (dict(variants,long=ref*0),dict(variants,long=ref[:,1:]),
                dict(reversed(list(variants.items())))):
        try:
            paired(ref,bad,ids,reps=100)
        except AssertionError:
            pass
        else:
            raise RuntimeError('invalid input accepted')
    print('PROPOSAL_COMPARISON_OK')


if __name__=='__main__':
    run()

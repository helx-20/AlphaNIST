"""No self-pairs, tie boundaries or leakage across adjacent short episodes."""
import numpy as np
from drift_starts import rank,repeat,summaries,TASKS


if __name__=='__main__':
    lo,hi=rank(np.array([.1,.5,.5,.8,.1]))
    assert lo.tolist()==[4,2,2,1,4] and hi.tolist()==[5,3,3,1,5]
    slot=np.array([2,2,2,4,4,7])
    pos=np.array([True,True,False,True,False,True])
    r=repeat(slot,pos,dict(same=pos,other=~pos))
    assert r['events']==4 and r['slots']==3 and r['maximum']==2
    assert r['other_attempts']==5 and r['events_with_peers']==3
    assert r['peers']['same']==dict(other_hits=2,by_pair=.4,by_index=1/3)
    assert r['peers']['other']['other_hits']==3 and r['same_slot_pair_rate']==1/6
    r=repeat(slot,slot==7,dict(same=pos))
    assert r['peers']['same']['by_pair'] is None and r['same_slot_pair_rate'] is None
    n=5*12
    x=np.zeros((5,n,6),int)
    ids=np.arange(n)
    x[:,:,0]=ids+np.arange(5)[:,None]*n
    x[:,:,1]=ids
    x[:,:,3]=1
    x[1,::12,4:]=1
    x[1,1::12,3]=0
    x[2,1::12,0]=x[1,1::12,0]
    x[2,1::12,2]=1
    x[2,1::12,4:]=1
    scores=np.zeros((5,n))
    scores[1,::12]=1.
    scores[1,1::12]=.7
    scores[0,1::12]=.8
    # A high score before the episode and another at reset must not count as a later opportunity.
    scores[2,1::12]=np.arange(5)*.2
    task=x[:,:,1]//12
    test=(scores>.1)&(x[:,:,2]>0)
    extra=dict(score_request=test,score_issued=test)
    d=summaries(x,task,scores,extra,1,4)
    for j,k in enumerate(TASKS):
        s=d[k]
        assert s['n']==12 and s['first']['top_strict']==1 and s['first']['ranks']==[1]
        assert s['later']['events']==1 and s['later']['rank_range']==[2,2]
        assert s['later']['score_request']==int(j>0) and s['later']['positive_decisions']==1
    print('DRIFT_STARTS_OK')

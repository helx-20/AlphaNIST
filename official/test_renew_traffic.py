"""Last legal termination, a late still-alive copy, and two failures of a single start."""
import numpy as np
from renew_traffic import W,summarize


def main():
    at=np.array([0,1,2,3,32*W+2,33*W,350*W+2,344*W+3])
    s=np.array([0,1,2,3,2,4,2,3])
    move=np.array([[32,0,2,0,0,0,2,32],[344,1,3,0,1,1,3,344]])
    # The second source is born at time 312. Its copy is still in progress after six steps.
    move[1,4]=312*W+1
    move[1,7]=32
    at=np.r_[at,312*W+1]
    s=np.r_[s,1]
    fail=np.array([[32*W,0,0,1,.5],[349*W+2,0,0,0,.5]])
    pred=np.ones((2,4))
    v=summarize(move,pred,np.arange(5),at,fail,350,s)
    assert v[0]['early']==v[0]['roots']==v[0]['extra']==v[0]['both_failed']==1
    assert v[0]['steps']==318 and v[0]['cross_steps']==286
    assert v[1]['early']==0 and v[1]['steps']==6 and v[1]['censored']==1
    assert v[1]['acted']==2 and v[2]['acted']==1 and v[3]['acted']==1
    v=summarize(move,pred,np.arange(5),at,fail,350,s,detail=True)
    assert v[0]['twice_failed']==1 and v[0]['parent_failed']==0 and v[0]['child_failed']==0
    assert v[1]['split_open']==1 and v[1]['split_open_failed']==0 and v[1]['no_split_success']==1
    assert v[4]['no_split_open']==1 and sum(b['no_split_open'] for b in v)==1
    at2=np.r_[at,347*W+1]
    f2=np.array([[349*W+2,0,0,0,.5],[346*W+1,312*W+1,1,1,.5],[311*W+1,1,1,1,1.]])
    v=summarize(move,pred,np.arange(5),at2,f2,350,np.r_[s,1],detail=True)
    assert v[0]['child_failed']==1 and v[0]['parent_failed']==0 and v[0]['twice_failed']==0
    assert v[1]['no_split_failed']==1 and v[1]['split_open_parent_failed']==1 and v[1]['no_split_open']==1
    assert v[1]['roots']==2 and v[1]['parent_failed']==0
    print('last legal terminal, repeated failed paths, missing tail outcomes and acted starts passed')


if __name__=='__main__':
    main()

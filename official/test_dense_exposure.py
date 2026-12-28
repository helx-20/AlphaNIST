"""Synthetic slot mergers, terminal clock and audit consistency checks."""
import numpy as np
from dense_exposure import failed_rows,group


def test():
    # End index within a card is (last physical training tick, lane), distinct across accounts.
    resets=np.array([[0,0],[1,1],[16,0],[100,3],[701,4]],dtype=np.int32)
    offset=np.array([0,0,308,0,0])
    rows=np.array([[14,0,0,1,3.,1.,0],[98,16,0,0,1.,2.,3],[699,1,1,0,2.,4.,1]])
    rows=rows.astype(np.float64)
    def make(rows=rows,offset=offset):
        return failed_rows(rows,resets,offset,nslot=5,width=2)
    d=make()
    assert d['length'].tolist()==[8,42,350]
    c=np.array([[0,1,2,3,4],[2,0,0,0,0]])
    seen=c[1]
    counts=np.array([[58,3,2,1],[350,1,1,0],[0,0,0,0],[67,2,0,0],[5,0,0,0]])
    x=group(c[0],seen,counts,d)
    assert x['loss']['ess']==49/21 and x['loss']['slot_ess']==49/25
    assert x['raw']['ess']==36/14 and x['raw']['slot_ess']==36/20
    assert x['total']==3 and x['distinct']==2 and x['historical_distinct']==1 and x['historical']==2
    assert x['history']['failure_only']['total']==2
    assert x['regular_short']==1 and x['restart']==1 and x['restart_unsafe']==0
    assert x['tasks'][1]['loss']['new_mass']==4 and x['tasks'][3]['loss']['ess'] is None
    assert x['safety_by_age']==[1,0,0,0] and x['drawn_distinct']==4 and x['completed_distinct']==3
    doubled={k:np.concatenate([v,v]) for k,v in d.items()}
    y=group(c[0],seen,counts*2,doubled)
    assert y['loss']['slot_ess']==x['loss']['slot_ess'] and y['loss']['ess']==2*x['loss']['ess']
    for i,j,t in [(1,1,0),(1,1,17),(1,2,4),(1,3,2),(0,5,0),(1,4,np.nan),(2,0,697),(1,0,97)]:
        v=rows.copy()
        v[i,j]=t
        try:
            make(v)
        except AssertionError:
            pass
        else:
            raise AssertionError((i,j))
    try:
        make(offset=np.zeros_like(offset))
    except AssertionError:
        pass
    else:
        raise AssertionError('wrong timeout accepted')
    print('terminal weights, cross-card union and replay clocks passed')


if __name__=='__main__':
    test()

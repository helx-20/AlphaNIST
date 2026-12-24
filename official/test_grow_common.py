"""Replicas, shared denominators, censoring and simultaneous failures at the cooldown."""
import numpy as np
from grow_common import table,boundary,cells


def test():
    tasks=np.array([0,1,2,3,4,4,0])
    mask=np.array([1,1,1,1,0,1,1],bool)
    r=dict(when=np.array([0,0,2,3,300,340,351,400,400,401,450,700]),
           slots=np.array([0,1,4,5,2,3,6,6,3,2,3,0]),
           where=np.array([0,0,1,2,3,4,6,5,8,9]),
           terminal=np.array([10,12,32,34,350,401,401,402,402,416]))
    r['birth']=r['when'][r['where']]
    r['slot']=r['slots'][r['where']]
    a,p,_=table([r],mask,tasks,400,False)
    b,q,_=table([r],mask,tasks,700,False)
    c,w,_=table([r],mask,tasks,700,True)
    assert a['eligible']==6 and a['failed']['total']==3 and a['per_10k']==5000
    assert b['eligible']==10 and b['failed']['total']==6 and b['per_10k']==6000
    assert c['eligible']==5 and c['failed']['total']==5 and not w[6]
    r=boundary([r],q&~p,tasks,400,700)
    assert r['prior_only']['total']==2 and r['tied']['total']==1 and r['new_only']['total']==0
    v=cells([p,q,w],mask,tasks)
    assert v['UPT']['total']==3 and v['P']['total']==1 and v['PT']['total']==2
    assert v['none']['total']==0
    empty=table([],mask,tasks,700,True)[0]
    assert empty['per_10k'] is None and empty['eligible']==0
    print('matched support, censoring, repeated failures and crossing ties verified')


if __name__=='__main__':
    test()

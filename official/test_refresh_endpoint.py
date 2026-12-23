"""Check matched outcomes, repeated slots, opposite changes and task boundaries."""
from copy import deepcopy

import numpy as np

from fixed_five import TASKS
from refresh_endpoint import compare,reconcile,support
from test_seed_selection import reject


if __name__=='__main__':
    # Repeated slot numbers in other banks and tasks must count as separate starts.
    slots=np.tile((np.arange(20)//2)[None,None,:],(5,5,1))
    a=np.zeros_like(slots)
    t=a+90
    b=a.copy()
    u=t.copy()
    a[0,0,0]=1
    b[0,0,1]=1
    a[1,0,0],t[1,0,0]=2,375
    b[0,1,0]=1
    b[2,2,0],u[2,2,0]=2,375
    a[3,4,0:2]=1
    q=compare({'fixed':(a,t),'fresh':(b,u)},slots,'fixed','fresh',reps=100)
    assert q['slots']==dict(total=250,improved=2,worse=2,equal=246,both_directions=1,net=1)
    row=q['outcomes']['clean']
    assert (row['won'],row['lost'],row['net'])==(4,3,1)
    assert row['by_bank']==[-1,1,-1,2,0] and row['by_task']==[1,-1,-1,0,2]
    assert q['transition']==[[493,2,1],[3,0,0],[1,0,0]]
    assert q['outcomes']['safety']['net']==-1 and q['outcomes']['timeout']['net']==0
    reverse=support(b,a,slots)
    assert reverse['net']==-1 and reverse['both_directions']==1
    reject(lambda:support(a,b+4,slots))
    v=dict(wins=4,losses=3,**{k:row[k] for k in (*TASKS,'net','macro','other_four','by_task','by_bank')})
    reject(lambda:reconcile(q,v))
    reconcile(q,v,expected_slots=250)
    s=deepcopy(q)
    s['slots']['total']=37530
    reject(lambda:reconcile(s,v))
    changed=deepcopy(v)
    changed['macro']['interval'][1]+=0.1
    reject(lambda:reconcile(q,changed,expected_slots=250))
    print('REFRESH_ENDPOINT_OK')

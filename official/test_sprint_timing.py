"""Check orientation, correspondence, category conservation, inclusive thresholds, and version order."""
import numpy as np
from copy import deepcopy
import json
from pathlib import Path
import sys
from long_panel import indicators
from sprint_timing import partition,transitions,pair
from sprint_timing_note import read,render,validate,table


def test():
    p=np.zeros((5,5,4096),dtype=int)
    t=p+100
    a=indicators(p,t)
    q=p.copy()
    q[3,2,:2]=1
    q[1,2,0]=2
    t[1,2,0]=375
    t[2,0,0:4]=101
    b=indicators(q,t)
    r=transitions(a,b,pair(a,b))
    m=np.array(r['matrix'])
    assert m[2,0,2]==2 and m[2,0,3]==1
    assert r['by100'][2]==[0,2,1]
    assert np.array_equal(table(m).sum(0),[7,4,2,1,3])
    assert np.array_equal(table(m.transpose(0,2,1)).sum(0),[-7,-4,-2,-1,-3])
    b['clean'][1,2,0]=True
    try:
        partition(b)
    except AssertionError:
        return
    raise AssertionError('overlapping categories')


def prior(k):
    rows=read(k)
    assert np.sum(
           [r['transitions']['sprint_plain']['by100'][4] for r in rows[:3]],0).tolist()==[-340,-93,-7]
    t=render(rows)
    assert '100 步内' in t and '前七维' in t and t.count('](sprintTiming')==2*(k-72)
    root=Path(__file__).resolve().parent
    d=json.loads((root/'sprintPoint75.json').read_bytes())
    for i in range(5):
        x=deepcopy(rows[2])
        if i==0:
            x['transitions']['sprint_plain']['matrix'][2][0][0]+=1
        elif i==1:
            x['data']['price']['model']='0'*64
        elif i==2:
            x['transitions']['price_plain']['early'][1]+=123
        elif i==3:
            x['data']['sprint']['sigma'][0]=0.
        else:
            x['transitions']['sprint_plain']['by100'][1][1]-=1
        try:
            validate(d,x)
        except AssertionError:
            continue
        raise AssertionError(i)


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        prior(int(sys.argv[1]))
    print('Timing: paired task and transition margins, standard deviations and bad columns OK')

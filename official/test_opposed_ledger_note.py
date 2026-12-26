"""Exercise published occupancy/accounting checks with synthetic lane records."""
from copy import deepcopy
from pathlib import Path
from opposed_ledger import combine,aggregate,GATE,TASKS
from opposed_ledger_note import verify_part,load,render
import sys


def fixture():
    group=[]
    proof=[]
    for s in (74,75):
        q=dict(count=50,paired=250,same_block=200,past_block=50,past_pairs=20,crossed=20,
               exits=49,active=1,src_end=34,dst_end=20,both=5,source=300,copy=350,source_alone=50,copy_alone=100)
        v=dict(acted=1000,raw=140,roots=110,extra=30,steps=350,original_steps=300,cross_steps=75,
               total_steps=104857600,selected=50,safety=102)
        z=dict(chosen=250,checks=15999,nominal=639960,limited_by_age_or_history=32,
               limited_by_space=639678,vetoes=0)
        group.append(dict(seed=s,visits=[v.copy() for _ in TASKS],pairs=[q.copy() for _ in TASKS],capacity=z))
        proof.append(dict(**combine(group[-1]['pairs']),seed=s,ticks=128000,error=0.,matched=20))
    m=dict(roots=900,split=49,opposite=10,both=29,raw=120)
    tasks=[{k:2*v for k,v in m.items()} for _ in TASKS]
    a=dict(**aggregate(group,4000),ranks=group,mature=dict(tasks=tasks,all=combine(tasks)),time={'training':[1000.,1001.]})
    return dict(seed=74,updates=4000,gate=GATE,tasks=TASKS,margin=350,opposed=deepcopy(a),sprint=deepcopy(a),proof=proof)


def test():
    d=fixture()
    verify_part(d,None,'sprint',74,4000)
    assert '71.43%' in render([d]) and '500' in render([d])
    for path in ('gate','margin','sprint.total.selected','sprint.total.raw','sprint.common.paired',
                 'sprint.common.active','sprint.capacity.chosen','sprint.mature.all.split','sprint.mature.all.opposite'):
        y=deepcopy(d)
        *loc,key=path.split('.')
        p=y
        for k in loc:
            p=p[k]
        p[key]=0
        try:
            verify_part(y,None,'sprint',74,4000)
        except AssertionError:
            continue
        raise AssertionError(path)
    print('OPPOSED_LEDGER_NOTE checked fixture and 9 corruptions')


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        end=int(sys.argv[2])
        legs=load(root,end)
        assert len(legs)==(1 if end==74 else 2)
        assert render(legs)
        print('OPPOSED_RECEIPTS_OK',end)

"""Additional checks for the two open-entropy refit frequencies."""
from copy import deepcopy
from pathlib import Path

import torch

import frequency_clock as c
from frequency_risk import labels,schedule
from test_frequency_clock import reject


def test_terminal_clock():
    lines=[]
    for i in range(1,101):
        if i in (50,100):
            step=32*i
            lines.extend([f'FLOW_FIT {step}',f'FLOW_READY 1 {step}',f'FLOW_READY 0 {step}'])
        t=33 if i in (50,100) else 2 if i<=80 else 3
        lines.extend([f'Learning iteration {72000+i}/72101',f'Iteration time: {t:.2f}s'])
    result=c.clock(lines,[1600,3200],100,72000)
    assert result['excess']==62 and result['events'][-1]['base']==2
    wrong=lines.copy()
    wrong[-2]='Learning iteration 72100/72100'
    reject(c.clock,wrong,[1600,3200],100,72000)
    reject(c.clock,lines,[1600,3200],100,64000)
    reject(c.clock,lines[:-1],[1600,3200],100,72000)


def test_terminal_counts():
    original=(c.WIDTH,c.SIZE)
    try:
        c.WIDTH,c.SIZE=2,4
        q=torch.tensor([[.25]*4,[.25]*4,[.625,.125,.125,.125]],dtype=torch.float64)
        u=torch.tensor([.1,.9,.3,.8,.5],dtype=torch.float64)
        raw=torch.tensor([[0,0],[1,3],[64000,1],[64002,3],[128000,2]],dtype=torch.int32)
        counts=torch.tensor([[1,1,0,1],[0,0,1,1],[0,0,0,0]])
        s=dict(seed=760074,total=5,uniforms=u,resets=raw,versions=q,
               tick=64000,after=[32000,64000],reset_offset=[3,5],per_version=counts)
        args=(74,[32000,64000],64000,q[0])
        assert c.tape(s,*args)[3]==[3,5]
        other=deepcopy(s)
        other['per_version'][-1,0]=1
        reject(c.tape,other,*args)
        reject(c.tape,dict(s,tick=64001),74,[32000,64000],64001,q[0])
        reject(c.tape,dict(s,tick=64001,after=[64000,64001],reset_offset=[5,5]),74,[64000,64001],64001,q[0])
        reject(c.tape,dict(s,after=[32000,64001]),74,[32000,64001],64000,q[0])
        reject(c.tape,dict(s,reset_offset=[2,4]),*args)
    finally:
        c.WIDTH,c.SIZE=original


def test_pair():
    plan=c.OPEN
    assert plan.periods==4 and plan.start==72000 and plan.stop==76000
    assert plan.seeds==(74,75) and plan.ticks==128000
    assert [labels(i,plan) for i in range(4)]==[
        ['shared72'],['one73','shared72'],['one74','one73','two74'],['one75','one74','two74']]
    assert schedule(0,plan)==(0,31650)
    assert schedule(3,plan)==(96001,127650)
    reject(schedule,4,plan)
    reject(labels,4,plan)
    f=Path(__file__).with_name('reachgrowplain72.json')
    if f.exists():
        assert plan.parent(f)['age']==72000
        reject(c.ORIGINAL.parent,f)


if __name__=='__main__':
    test_terminal_clock()
    test_terminal_counts()
    test_pair()
    print('open-entropy windows, terminal timing, table transitions and empty final versions passed')

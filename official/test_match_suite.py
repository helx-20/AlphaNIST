"""Signed safety decomposition, paired interactions, and shared-RNG checks."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from match_note import render
import numpy as np
import torch

from match_stream import compare,RUNS
from match_suite import effects,ORDER,RISK,FLAT,training,MATCH_ENTROPY,TABLE,PARENTS


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('invalid pair was accepted')


def fixtures():
    slots=np.tile(np.arange(24)//3,(5,5,1))
    panel={}
    for m,row in zip(ORDER,((1,2,2),(2,1,1,1),(1,1,1,2,2,2),(1,2,2,2,2)),strict=True):
        y=np.zeros_like(slots)
        y[...,:len(row)]=row
        panel[m]=(y,np.where(y==2,375,73))
    return panel,slots


def check():
    panel,slots=fixtures()
    d=effects(panel,slots,200)
    stats=d['comparisons']
    for k,row in zip(('closed','open','interaction','cool_risk','cool_flat'),
                     ((3,2,1),(1,-2,3),(2,4,-2),(1,2,-1),(-1,-2,1)),strict=True):
        values=stats[k]
        for key,n in zip(('clean','safety','timeout'),row,strict=True):
            x=values[key]
            assert x['net']==25*n and x['by_task']==x['by_bank']==[5*n]*5
            assert abs(x['pp']-100*n/24)<1.e-9
            assert x['interval'][0]<=x['interval'][1]
        assert ('joint' in values['clean'])==(k in d['joint'])
    panel[FLAT[0]]=panel[RISK[0]]
    panel[FLAT[1]]=panel[RISK[1]]
    same=effects(panel,slots,100)
    for k in same['joint']:
        assert same['comparisons'][k]['clean']['joint']==[0.,0.]
    u=torch.arange(200,dtype=torch.float64)/200
    data={k:(u[:180+j].clone(),torch.arange(180+j)+(k in FLAT)) for j,k in enumerate(ORDER)}
    values=compare(data,68)
    assert values['common']['size']==180 and values['same_slot']==0
    data[RISK[0]][1][-1]+=1
    reject(compare,data,68)
    data[RISK[0]][1][-1]-=1
    data[FLAT[0]][0][17]+=1.e-9
    reject(compare,data,68)


def synthetic():
    records={}
    p=PARENTS['growplain']
    for m in ORDER:
        k=m[:-2]
        first=[['equal',m in FLAT,'weight']]*2
        actions=[dict(seed=j,update='e',before=['b']*32,after=['a']*32,actions=['x']*32) for j in (68,69)]
        r=dict(stem=RUNS[m],solver_faults=0,age=59000,first=first,actions=actions,
               initial=[m in FLAT]*2)
        if m=='growplain59':
            r.update(entropy_on=1000,entropy_off=0,ticks=32000,parent=p['actor'],changes=[])
        else:
            t=TABLE if m in FLAT else p['table']
            r.update(table=t,start=p['actor'],initial_lr=p['lr'],updates=1000,entropy=MATCH_ENTROPY.get(k,0.),
                     reference=dict(table=t,donor_table=p['table'],risk=p['risk'],model=p['model'],global_mass=0.))
        records[m]=r
    return records


def check_doc():
    panel,slots=fixtures()
    # Full shape exercises task and bank aggregation. No simulated observations are used here.
    slots=np.tile(np.arange(4096)//16,(5,5,1))
    panel={k:tuple(np.resize(a,slots.shape) for a in v) for k,v in panel.items()}
    d=effects(panel,slots,100)
    d['setup']=training(synthetic())
    v={'by_seed':[dict(seed=s,common={'size':5000},risk={'size':5300},flat={'size':5000},same_slot=32)
                  for s in (68,69)]}
    text=StringIO()
    with redirect_stdout(text):
        render(d,v)
    doc=text.getvalue()
    assert '前三项同时' in doc and '模型' in doc and '5,300' in doc and 'RJ45' in doc
    assert not any(k in doc for k in ('nan','inf','None','-0.000'))


def check_proof():
    records=synthetic()
    assert len(training(records)['first'])==6
    for k,bad in [('growplain59',dict(changes=[1])),('reclose59',dict(table=TABLE)),
                  ('matchclose59',dict(initial=[True,False])),('matchopen59',dict(entropy=0.)),
                  ('matchopen59',dict(first=[['other','slot','weight']]*2))]:
        v=deepcopy(records)
        v[k].update(bad)
        reject(training,v)


if __name__=='__main__':
    torch.set_num_threads(2)
    check()
    check_proof()
    check_doc()
    print('matched evaluation checks passed')

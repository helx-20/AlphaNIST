"""Evaluate mixed-bank rules against the same-budget, same-schedule uniform control."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from catalog_pairs import METHODS,DIVISOR
from catalog_state import AGES
from catalog_transfer import lookup
from five_banks import BANKS,OFFICIAL
from five_development import audit,five_log,summary,run as old
from fixed_five import STAMP,TASKS,verify
from global_suite import source as direct,ARMS,lanes
from long_panel import read_lanes,indicators
from refresh_endpoint import compare
from state_risk import digest

CONTROL='flatplain'
METHODS_ALL=(*ARMS,*METHODS,'adaptive')


def label(m,age):
    assert m in METHODS_ALL and age in AGES
    return m+str(age//1000)


def source(root,name):
    arm,age=next((m,t) for m in METHODS_ALL for t in AGES if label(m,t)==name)
    if arm not in METHODS:
        return direct(root,name)
    path,v=lookup(root,arm,age)
    assert path.name==f'model_{age}.pt' and v['parent']==OFFICIAL
    assert v['method']==arm and v['divisor']==DIVISOR[arm]
    assert v['age']==age and v['ticks']==(age-54000)*32 and not v['solver_faults']
    assert v['entropy_on']==min(4000,age-54000) and v['entropy_off']==max(0,age-58000)
    return path,dict(sha=v['model']['sha'],release=digest(path.parent/'record.json'),
                     **{k:v[k] for k in ('age','parent','divisor','method','log','initial','training',
                                       'pilot','history','lr','entropy_on','entropy_off')})


def job(root,host,name,seed):
    assert host=='original' and seed in BANKS and any(name==label(m,t) for m in METHODS for t in AGES)
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    path,record=source(root,name)
    return folder,path,record['sha'],record['log'],BANKS[seed]


def study(root,age):
    assert age in AGES
    names=[label(m,age) for m in METHODS_ALL]
    sources={m:source(root,m) for m in names}
    models={m:(m,z[0]) for m,z in sources.items()}
    training={m:z[1] for m,z in sources.items()}
    origin=training[label('histplain',age)]['initial']
    for key in METHODS:
        a=training[label(key,age)]
        assert (a['initial']==origin)==(key!=CONTROL)
    bank_rows=[]
    slots=[]
    panel={m:[] for m in names}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        row,raw,ids=audit(folder,seed,models)
        assert row['bank']==stamp and row['seed']==seed
        logs={}
        for m in names:
            v=row['models'][m]
            assert v['sha']==training[m]['sha']
            logs[m]=five_log('original',m,seed,v,sources[m][0],training[m]['log'],folder)
            assert logs[m]['gpu'] in (0,1)
            panel[m].append(lanes(folder/(m+'.json'),v,raw[m]))
        bank_rows.append(dict(**row,logs=logs))
        slots.append(ids)
    result=dict(machine='original',at=age,parent=OFFICIAL,order=names,tasks=list(TASKS),
                trials=102400,slots=37530,manifest=STAMP,records=bank_rows,training=training,
                totals=summary(bank_rows,names))
    def get(name):
        p=Path(name)
        data=json.loads(p.read_bytes())
        assert verify(data)==verify(result)
        return data,digest(p)
    previous,d1=get(f'global{age//1000}both.json')
    assert previous['at']==age and previous['group']=='both'
    for name in previous['order']:
        for k in ['totals','training']:
            assert result[k][name]==previous[k][name]
        for a,b in zip(previous['records'],bank_rows,strict=True):
            for k in ('logs','models'):
                assert a[k][name]==b[k][name]
    start,d2=get('officialFive.json')
    assert start==old(root,55)
    base,ix=read_lanes(root,[start])
    data={m:np.stack(panel[k],axis=1) for m,k in zip(METHODS_ALL,names,strict=True)}
    data['adaptive54']=base['official']
    assert np.array_equal(ix,np.stack(slots)) and int((data['adaptive54'][0]==0).sum())==100823
    result.update(official=d2,previous=d1)
    return result,data,ix


def compare_all(data,slots,reps=5000):
    assert set(data)==set(METHODS_ALL)|{'adaptive54'}
    assert all(v.shape==(2,*slots.shape) for v in data.values())
    pairs=[(CONTROL,k) for k in METHODS_ALL if k!=CONTROL]
    pairs.extend([('adaptive54',k) for k in METHODS])
    pairs.extend([('adaptive',k) for k in METHODS])
    pairs.extend([('histplain','histlight'),('histplain','histtree'),('histtree','histlight'),
                  ('poolplain','histplain'),('pooltree','histtree')])
    assert len(set(pairs))==len(pairs)
    counts={name:{k:int(v.sum()) for k,v in indicators(*row).items()} for name,row in data.items()}
    results={}
    for ref,m in pairs:
        result=compare(data,slots,ref,m,reps)
        for field,v in result['outcomes'].items():
            assert v['net']==counts[m][field]-counts[ref][field]
        results[m+'_minus_'+ref]=result
    return dict(counts=counts,pairs=results,bootstrap=reps)


def run(root,age):
    report,panel,slots=study(root,age)
    stats=compare_all(panel,slots)
    for m in METHODS_ALL:
        assert stats['counts'][m]['clean']==report['totals'][label(m,age)]['success']
    return dict(**report,**stats,reference=CONTROL,closed_endpoint=age==59000)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==3
        print(json.dumps(run(root,int(sys.argv[2])),indent=2,allow_nan=False))

"""Validate the fixed test panel for fresh training pairs and write a private paired-lane certificate."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import BANKS,OFFICIAL
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from long_panel import indicators
from replica_build import SEED_PAIRS
from replica_choice import check,CONTROL
from replica_metric import binding,check_slots,label,outcome
from replica_release import lookup,AGES
from search_scoring import contrasts
from state_risk import digest


def selection():
    f=Path('replicaChoice63.json')
    return check(json.loads(f.read_bytes())),digest(f)


def spec(key):
    winner,proof=selection()
    method,seed,age,number=next((m,s,t,r)
        for r,pair in enumerate(SEED_PAIRS,1) for s in pair
        for m in (CONTROL,winner) for t in AGES if key==label(m,s,t))
    return method,seed,age,number,proof


def source(root,key):
    m,s,t,number,proof=spec(key)
    path,r=lookup(root,m,s,t)
    assert r['method']==m and r['seed']==s and r['age']==t and r['choice']==proof
    assert path.name==f'model_{t}.pt' and r['parent']==OFFICIAL and not r['solver_faults']
    assert r['entropy_on']==min(t-54000,4000) and r['entropy_off']==max(t-58000,0)
    data={k:r[k] for k in ('method','seed','age','parent','log','arm','choice','pilot','initial','lr',
                            'entropy_on','entropy_off','training','changes')}
    return path,dict(**data,sha=r['model']['sha'],release=digest(path.parent/'record.json'),round=number)


def job(root,machine,key,seed):
    assert machine=='original' and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert not any((folder/(key+t)).exists() for t in ('.json','-summary.json'))
    assert digest(folder/'bank.pt')==BANKS[seed]
    path,info=source(root,key)
    return folder,path,info['sha'],info['log'],BANKS[seed]


def study(root,number,age):
    winner,proof=selection()
    assert number in (1,2) and age in AGES
    seeds=SEED_PAIRS[number-1]
    order=[label(m,s,age) for s in seeds for m in (CONTROL,winner)]
    sources={k:source(root,k) for k in order}
    training={k:d for k,(_,d) in sources.items()}
    models={k:(k,z[0]) for k,z in sources.items()}
    assert len({tuple(v['initial']) for v in training.values()})==4
    for m in (CONTROL,winner):
        assert len({training[label(m,s,age)]['pilot'] for s in seeds})==1
    records=[]
    ix=[]
    panels={name:[] for name in order}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        row,raw,ids=audit(folder,seed,models)
        assert row['seed']==seed and row['bank']==stamp
        logs={}
        for name in order:
            rec=row['models'][name]
            assert rec['sha']==training[name]['sha']
            logs[name]=five_log('original',name,seed,rec,sources[name][0],training[name]['log'],folder)
            assert logs[name]['gpu'] in (0,1)
            panels[name].append(lanes(folder/(name+'.json'),rec,raw[name]))
        records.append(dict(**row,logs=logs))
        ix.append(ids)
    slots=np.stack(ix).astype(np.int64)
    check_slots(slots)
    report=dict(machine='original',at=age,parent=OFFICIAL,order=order,tasks=list(TASKS),
                trials=102400,slots=37530,manifest=STAMP,records=records,training=training,
                totals=summary(records,order),round=number,seeds=list(seeds),
                choice=proof,selected=winner,control=CONTROL)
    verify(report)
    y=np.stack([np.stack(panels[k],axis=1) for k in order]).reshape(2,2,2,*slots.shape)
    for j,k in enumerate(order):
        a=indicators(*y[j//2,j%2])
        assert a['clean'].sum((0,2)).tolist()==report['totals'][k]['by_task']
        report['totals'][k]['by100']=int(a['by100'].sum())
    return report,y,slots


def certificate(report,y,slots,file):
    assert report['at']==59000 and y.shape==(2,2,2,*slots.shape)
    clean=y[:,:,0]==0
    data=BytesIO()
    np.savez_compressed(data,slots=slots,clean=clean,binding=np.array(binding(report)))
    raw=data.getvalue()
    if not file.exists():
        with file.open('xb') as handle:
            handle.write(raw)
    assert file.read_bytes()==raw
    return sha256(raw).hexdigest()


def effect(panel,slots):
    r=outcome(panel[:,:,0]==0,slots)
    gains={}
    for status,key in [(1,'safety'),(2,'timeout')]:
        n=(panel[:,:,0]==status).sum((2,3,4))
        gains[key]=(n[:,1]-n[:,0]).tolist()
    assert all(gains['safety'][i]+gains['timeout'][i]+p['net']==0 for i,p in enumerate(r['pairs']))
    return r,gains


def run(root,number):
    report,panel,slots=study(root,number,59000)
    proof=certificate(report,panel,slots,Path(f'replicaRound{number}.npz'))
    result,gains=effect(panel,slots)
    assert report['choice']==selection()[1]
    for k,row in report['totals'].items():
        row.update(vs_start=row['success']-100823,vs_official59=row['success']-100834)
    return dict(**report,proof=proof,effect=result,passed=result['passed'],change=gains)


def stability(root,number):
    file=Path(f'replicaRound{number}.json')
    endpoint=json.loads(file.read_bytes())
    reports,panels,keys=zip(*(study(root,number,t) for t in AGES),strict=True)
    assert all(np.array_equal(v,keys[-1]) for v in keys)
    assert all(endpoint[k]==reports[-1][k] for k in ('records','training','choice','order'))
    assert endpoint['effect']==effect(panels[-1],keys[-1])[0]
    x=np.stack([p[:,:,0]==0 for p in panels]).astype(np.int8)
    diff=x[:,:,1]-x[:,:,0]
    z=diff.mean(0)
    fields=['first','second','mean']
    result=contrasts(np.stack([z[0],z[1],z.mean(0)],-1),keys[-1],fields)
    net=diff.sum((2,3,4))
    assert np.array_equal(net[-1],[p['net'] for p in endpoint['effect']['pairs']])
    assert abs(result['mean']['macro']['pp']-100*diff.mean())<1.e-10
    return dict(endpoint=digest(file),selected=endpoint['selected'],seeds=endpoint['seeds'],
                ages=list(AGES),net=net.tolist(),total=net.mean(0).tolist(),mean=float(net.mean()),
                intervals=result,consistently_positive=bool((net.mean(0)>0).all()),
                stages=[{k:d[k] for k in ('at','totals','training','records')} for d in reports[:2]])


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==4 and sys.argv[2] in ('endpoint','stability')
        fun=run if sys.argv[2]=='endpoint' else stability
        print(json.dumps(fun(root,int(sys.argv[3])),allow_nan=False,indent=2))

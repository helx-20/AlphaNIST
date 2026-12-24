"""Compare the additional history model to the two archived policies on exactly the old panels."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from explore_build import generate
from explore_condition import CANDIDATE,CHOICE,FIRST,CONTROL,SELECTED
from explore_effect import analyze,AGES,METHODS
from five_banks import BANKS,OFFICIAL
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots,label
from replica_suite import study
from state_risk import digest


def release():
    import history_release63
    assert Path(history_release63.__file__).read_bytes()==generate()
    return history_release63


def spec(key):
    row,=[(s,t) for s in FIRST for t in AGES if key==label(CANDIDATE,s,t)]
    return row


def source(root,key):
    s,t=spec(key)
    path,r=release().lookup(root,CANDIDATE,s,t)
    assert r['method']==CANDIDATE and r['choice']==CHOICE and r['exploratory'] is True
    assert (r['seed'],r['age'])==(s,t) and r['arm']=='control'
    assert path.name==f'model_{t}.pt' and r['parent']==OFFICIAL and not r['solver_faults']
    assert r['entropy_on']==min(t-54000,4000) and r['entropy_off']==max(t-58000,0)
    data={k:r[k] for k in ('method','seed','age','parent','log','arm','choice','condition','pilot',
                            'initial','lr','entropy_on','entropy_off','training','changes','exploratory')}
    return path,dict(**data,sha=r['model']['sha'],release=digest(path.parent/'record.json'))


def job(root,machine,key,seed):
    assert machine=='original' and seed in BANKS
    folder=root/'fiveBanks'/str(seed)
    assert not any((folder/(key+t)).exists() for t in ('.json','-summary.json'))
    assert digest(folder/'bank.pt')==BANKS[seed]
    path,info=source(root,key)
    return folder,path,info['sha'],info['log'],BANKS[seed]


def panel(root,t):
    old,base,expected=study(root,1,t)
    assert (old['selected'],old['control'])==(SELECTED,CONTROL) and old['choice']==CHOICE
    assert old['order']==[label(m,s,t) for s in FIRST for m in METHODS[:2]]
    end=Path('replicaRound1.json')
    if t==59000:
        pre=json.loads(end.read_bytes())
    else:
        earlier=json.loads(Path('replicaStability1.json').read_bytes())
        assert earlier['endpoint']==digest(end)
        pre,=[v for v in earlier['stages'] if v['at']==t]
    assert all(old[k]==pre[k] for k in ('training','records'))
    order=[label(CANDIDATE,s,t) for s in FIRST]
    sources={k:source(root,k) for k in order}
    train={k:d for k,(_,d) in sources.items()}
    seal=digest(Path('exploreCondition63.json'))
    assert len({v['pilot'] for v in train.values()})==1
    assert all(v['condition']==seal for v in train.values())
    models={k:(k,z[0]) for k,z in sources.items()}
    rows=[]
    ix=[]
    panels={k:[] for k in order}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        row,raw,ids=audit(folder,seed,models)
        assert row['seed']==seed and row['bank']==stamp
        logs={}
        for k in order:
            r=row['models'][k]
            assert r['sha']==train[k]['sha']
            logs[k]=five_log('original',k,seed,r,sources[k][0],train[k]['log'],folder)
            assert logs[k]['gpu'] in (0,1)
            panels[k].append(lanes(folder/(k+'.json'),r,raw[k]))
        rows.append(dict(**row,logs=logs))
        ix.append(ids)
    slots=np.stack(ix).astype(np.int64)
    check_slots(slots)
    assert np.array_equal(slots,expected)
    report=dict(machine='original',at=t,parent=OFFICIAL,order=order,tasks=list(TASKS),
                trials=102400,slots=37530,manifest=STAMP,records=rows,training=train,
                totals=summary(rows,order),seeds=list(FIRST),condition=seal,exploratory=True)
    verify(report)
    extra=np.stack([np.stack(panels[k],axis=1) for k in order])
    for j,k in enumerate(order):
        a=indicators(*extra[j])
        assert a['clean'].sum((0,2)).tolist()==report['totals'][k]['by_task']
        assert train[k]['initial']==old['training'][label(SELECTED,FIRST[j],t)]['initial']
    state=np.concatenate([base[:,:,0],extra[:,None,0]],axis=1)
    assert state.shape==(2,3,*slots.shape)
    return report,state,slots


def run(root):
    stages,states,slots=zip(*(panel(root,t) for t in AGES),strict=True)
    assert all(np.array_equal(v,slots[0]) for v in slots)
    report=analyze(np.stack(states),slots[0])
    return dict(stages=stages,analysis=report,choice=CHOICE,tasks=list(TASKS),
                condition=digest(Path('exploreCondition63.json')),manifest=STAMP,
                endpoint=digest(Path('replicaRound1.json')),stability=digest(Path('replicaStability1.json')))


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==2
        print(json.dumps(run(root),allow_nan=False,indent=2))

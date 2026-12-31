"""Check each CUDA 12 checkpoint against its own 88k parent and the original test slots."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from reason_manifest import seal,verify_reasons
from replica_metric import check_slots
from contact_late_panel import tables,check,ARMS,AGES,METHOD,BANKS,TWO,f
import node128_source as lib


def source(root,m,a):
    name=lib.key(88,METHOD[m],a)
    path,proof=lib.source(root,name)
    assert [lib.device(name,s) for s in BANKS]==[0,0,1,0,1]
    return name,path,proof['log'],proof


def collect(root,age):
    assert type(age) is int and age in AGES
    refs={}
    def prior(name):
        d=f.report(name)
        refs[name]=f.digest(Path(name))
        return d
    start=verify_reasons(prior('flexPoint88.json'))
    standard=prior(f'sevenPoint{age}.json')
    data={m:source(root,m,age) for m in ARMS}
    names=[v[0] for v in data.values()]
    ev={m:v[-1] for m,v in data.items()}
    assert len(set(names))==4 and len({v['sha'] for v in ev.values()})==4
    assert len({v['pilot'] for v in ev.values()})==4
    for m,v in ev.items():
        check(m,v,start['training'][m],age)
    records=[]
    slots=[]
    rows=[]
    for i,s in enumerate(BANKS):
        folder=root/'fiveBanks'/str(s)
        assert f.digest(folder/'bank.pt')==f.BANKS[s]
        rec,raw,ix=f.audit(folder,s,{n:(n,p) for n,p,_,_ in data.values()})
        for ref in (start,standard):
            assert all(rec[k]==ref['records'][i][k] for k in ('bank','seed','initial','slots'))
        logs={}
        batch=[]
        for m,(n,p,tag,v) in data.items():
            row=rec['models'][n]
            assert row['sha']==v['sha']
            logs[n]=f.five_log('original',n,s,row,p,tag,folder)
            assert logs[n]['gpu']==int(s in TWO)
            path=folder/(n+'.json')
            y,_=f.detail(path,row,f.lanes(path,row,raw[n]))
            batch.append(y)
        records.append(dict(**rec,logs=logs))
        slots.append(ix)
        rows.append(np.stack(batch))
    x=np.stack(rows,axis=1)
    assert x.shape==(4,5,5,4096)
    index=np.stack(slots)
    check_slots(index)
    doc=dict(at=age*1000,banks=BANKS,slots=37530,trials=index.size,scale=1.,runtime='cu126-warp12',
             manifest=f.STAMP,reference=refs,records=records,tasks=f.TASKS,training=ev,**tables(x))
    return seal(doc,ARMS,names),x,index


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2]))[0],indent=2,allow_nan=False))

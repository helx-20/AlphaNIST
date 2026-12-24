"""Same five test banks and same devices for an open parent and its entropy-free finish."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,verify
from global_suite import lanes
from grow_progress import same
from long69_report import analyze
from long_panel import indicators
from steady_source import source as old,device as parent_device
from plateau_source import source,device,parse,digest
from replica_metric import check_slots


def run(root,label,reps=5000):
    k=parse(label)
    a=k+1
    prior=f's{k}plain{k}'
    names=[label,prior]
    src={label:source(root,label),prior:old(root,prior)}
    train={n:d for n,(_,d) in src.items()}
    x,y=train[label],train[prior]
    assert x['parent']==y['sha']!=x['sha']
    assert (x['entropy_off'],x['entropy_on'],y['entropy_off'],y['entropy_on'])==(1000,0,0,4000)
    assert x['age']==y['age']+1000==a*1000
    records=[]
    slots=[]
    data={n:[] for n in names}
    models={n:(n,path) for n,(path,_) in src.items()}
    for seed,stamp in BANKS.items():
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for m in names:
            row=rec['models'][m]
            assert row['sha']==train[m]['sha']
            logs[m]=five_log('original',m,seed,row,src[m][0],train[m]['log'],folder)
            assert logs[m]['gpu']==(device if m==label else parent_device)(m,seed)
            data[m].append(lanes(folder/(m+'.json'),row,raw[m]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=k,at=a*1000,order=names,tasks=list(TASKS),trials=102400,slots=37530,
           manifest=STAMP,records=records,training=train,totals=summary(records,names))
    verify(d)
    sources={}
    for m,f in [(prior,f'steady{k}plain{k}.json')]:
        path=Path(f)
        same(d,json.loads(path.read_bytes()),[m])
        sources[f]=digest(path)
    panel={m:indicators(*np.stack(v,axis=1)) for m,v in data.items()}
    slots=np.stack(slots)
    check_slots(slots)
    result=analyze(panel,slots,{'finish':{label:1,prior:-1}},reps,'reach',a*1000)
    assert all(d['totals'][m]['success']==v['clean'] for m,v in result['counts'].items())
    return dict(**d,**result,inputs=sources)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))

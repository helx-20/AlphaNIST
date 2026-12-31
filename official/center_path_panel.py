"""Bind four on-host 86–88k trajectories to the 86k checkpoints and the same trial slots."""
import sys,json
from pathlib import Path
import numpy as np
import torch
import center_path_source as new
from center_path_source import HERE,PARENTS,digest
from five_banks import BANKS
from fixed_five import verify,STAMP,TASKS
from five_development import audit,five_log,summary
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from renew_report import pair

from search_scoring import batch
from pick_bracket import compare
ARMS=dict(zip(('WW','WM','RW','RM'),PARENTS,strict=True))
AGES=(87,88)
CARDS=[0,0,1,0,1]
SEEDS=tuple(BANKS)

def bound(path,files,pin=None):
    name=path.name
    h=digest(path)
    assert h==digest(HERE/name) and (pin is None or h==pin)
    assert files.setdefault(name,h)==h
    return json.loads(path.read_bytes())


def inspect(root,a):
    assert type(a) is int and a in AGES
    codes={c:new.key(86,m,a) for c,m in ARMS.items()}
    files={}
    paths={}
    native=bound(Path(f'pickLongPoint{a}.json'),files)
    verify(native)
    revisions=set()
    pilots={}
    for c,k in codes.items():
        tag=ARMS[c]
        p,v=new.source(root,k)
        assert [new.device(k,s) for s in BANKS]==CARDS
        assert v['age']==a*1000 and v['dataset']==tag and v['sha']==digest(p)
        assert v['entropy_on']==(a-86)*1000 and not v['entropy_off']
        paths[k]=p,v['sha'],v['log'],v
        revisions.add(v['code'])
        pilot=bound(Path(tag.capitalize()+'GrowplainS82U36.json'),files,v['pilot'])
        parent=bound(Path(f'pickLong118{PARENTS[tag]}86.json'),files,v['receipt'])
        assert v['parent']==pilot['parent']==parent['actor']
        pilots[c]=pilot
    assert len(set(x[1] for x in paths.values()))==4
    assert len({u['parent'] for u in pilots.values()})==2
    for x,y in [('WW','WM'),('RW','RM')]:
        for field in ('initial','first','parent','reference','start','initial_lr','bank','sim'):
            assert pilots[x][field]==pilots[y][field],field
        compare(pilots[x]['actions'],pilots[y]['actions'],82,True,True)
    assert len(revisions)==1
    force={k:[] for k in paths}
    records=[]
    slots=[]
    data={n:[] for n in paths}
    for i,(seed,h) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==h and seed==SEEDS[i]
        rec,raw,ix=audit(folder,seed,{n:(n,p[0]) for n,p in paths.items()})
        logs={}
        for c,k in codes.items():
            p,sha,tag=paths[k][:3]
            row=rec['models'][k]
            assert row['sha']==sha
            logs[k]=five_log('original',k,seed,row,p,tag,folder)
            assert logs[k]['gpu']==CARDS[i]
            data[k].append(lanes(folder/(k+'.json'),row,raw[k]))
            rows=json.loads((folder/(k+'.json')).read_bytes())['trials']
            assert all(v['flags']==['abnormal','assembly_contact_force','oob','success','time_out'] for v in rows)
            force[k].append(batch(np.array([v['outcome'] for v in rows])[...,1]).astype(bool))
        assert all(rec[z]==native['records'][i][z] for z in ('seed','bank','initial','slots'))
        records.append(dict(**rec,logs=logs))
        slots.append(ix)
    slots=np.stack(slots)
    check_slots(slots)
    names=list(paths)
    out=dict(order=names,codes=codes,scale=1.,runtime='cu126-warp12',at=a*1000,files=files,tasks=list(TASKS),slots=37530,trials=102400,
             records=records,training={k:x[3] for k,x in paths.items()},manifest=STAMP,totals=summary(records,names))
    verify(out)
    panels={c:indicators(*np.stack(data[k],axis=1)) for c,k in codes.items()}
    for c,k in codes.items():
        fbad=np.stack(force[k],axis=1)
        assert not (fbad & ~panels[c]['safety']).any()
        out.setdefault('force',{})[c]=fbad.sum((0,2)).tolist()
        for code,f in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert panels[c][code].sum((0,2)).tolist()==out['totals'][k][f]
    return out,panels,slots


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1]),int(sys.argv[2]))[0],indent=2,allow_nan=False))

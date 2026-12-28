"""The same seven policies evaluated at the pre-selected 60% noise level, separately."""
from pathlib import Path
import sys,json
import torch
import numpy as np

import noise_grid as old
import dense_scale as spec
from dense_scale import endpoint,metadata,make,CARDS,CELLS,SEEDS,BANKS,validate,digest,load
from fixed_five import verify,STAMP,TASKS
from five_development import audit,five_log,summary
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from renew_report import pair

START='g78r3'
GRID='0bd1e7b4331382efd8c4d6b9eb704357d2db9c89cb97bda95a9cda6c1a73defe'
PREV='506aa07210556667a2a285683e532949960f54a93b1a36db8fa877f583c6227a'


def read(f,h):
    assert digest(f)==digest(spec.HERE/f.name)==h
    return json.loads(f.read_bytes())


def reference(root):
    d=read(old.FILE,GRID)
    prev=read(Path('noiseGrid78full.json'),PREV)
    verify(prev)
    p=old.checkpoint(root,START)
    path,train=old.sources(root)['r']
    raw=load(path)['actor_state_dict']
    out=old.build(START,raw)
    validate(load(p),out)
    sig=digest(p)
    assert d['models'][START]==dict(**out['diagnostic'],sha=sig,gpu=CARDS)
    assert prev['totals'][START]['success']==101793 and old.CELLS[START]==('r',3)
    assert prev['totals'][START]['sha']==sig and out['diagnostic']['multiplier']==.6
    return p,sig,prev,train


def inspect(root,kind,include=False):
    assert kind in ('base','all')
    cells=list(CELLS)[:3 if kind=='base' else 6]
    model,h,prev,initial=reference(root)
    files={old.FILE.name:GRID,'noiseGrid78full.json':PREV}
    base=Path('densePoint88.json' if kind=='base' else 'returnPoint88.json')
    files[base.name]=digest(base)
    native=read(base,files[base.name])
    verify(native)
    for k in ('sha','log','age'):
        assert initial[k]==native['training']['s84plain84'][k]
    paths={START:(model,h,GRID)}
    for k in cells:
        f=metadata(k)
        m=CELLS[k]
        files[f.name]=digest(f)
        a=read(f,files[f.name])
        assert a==make(root,m,False)
        n=a['models'][k]
        assert n['source']==native['totals'][n['name']]['sha']
        assert a['train']==native['training'][n['name']]
        assert n['multiplier']==.6 and n['gpu']==CARDS
        paths[k]=(endpoint(root,k),n['sha'],files[f.name])
    names=list(paths)
    assert len(set(u[1] for u in paths.values()))==len(names)
    records=[]
    slot=[]
    pieces={n:[] for n in names}
    for i,(s,sha) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(folder/'bank.pt')==sha
        rec,raw,ix=audit(folder,s,{n:(n,f[0]) for n,f in paths.items()})
        logs={}
        for n,(p,h,t) in paths.items():
            row=rec['models'][n]
            assert row['sha']==h
            logs[n]=five_log('original',n,s,row,p,t,folder)
            assert logs[n]['gpu']==CARDS[i]
            pieces[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        r=prev['records'][i]
        assert all(rec[k]==r[k]==native['records'][i][k] for k in ('seed','bank','initial','slots'))
        assert rec['models'][START]==r['models'][START] and logs[START]==r['logs'][START]
        records.append(dict(**rec,logs=logs))
        slot.append(ix)
    check_slots(np.stack(slot))
    report=dict(order=names,files=files,scale=.6,slots=37530,trials=102400,tasks=list(TASKS),
                records=records,manifest=STAMP,totals=summary(records,names))
    verify(report)
    assert report['totals'][START]==prev['totals'][START]
    panel={n:indicators(*np.stack(v,axis=1)) for n,v in pieces.items()}
    for n,p in panel.items():
        for k,m in zip(('clean','safety','timeout'),('by_task','safety','timeout'),strict=True):
            assert p[k].sum((0,2)).tolist()==report['totals'][n][m]
    report['comparisons']={a+'_'+b:pair(panel[a],panel[b]) for i,a in enumerate(names) for b in names[:i]}
    return (report,panel,np.stack(slot)) if include else report


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))

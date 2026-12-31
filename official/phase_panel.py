"""Trace each arm to its original parent before comparing trials."""
import sys,json
from pathlib import Path
import numpy as np
import torch
import phase_scale as new
from phase_scale import HERE,ENDS,ARMS,CARDS,BANKS,SEEDS,digest
from fixed_five import verify,STAMP,TASKS
from five_development import audit,five_log,summary
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from renew_report import pair

from search_scoring import batch
from pick_bracket import compare
PARENTS=new.original.PARENTS


def bound(path,files,pin=None):
    name=path.name
    h=digest(path)
    assert h==digest(HERE/name) and (pin is None or h==pin)
    assert files.setdefault(name,h)==h
    return json.loads(path.read_bytes())


def confirm(stage,meta,train):
    k=new.key(stage)
    assert meta['n']==9600 and meta['seeds']==list(SEEDS)
    assert list(meta['models'])==[k]
    x=meta['models'][k]
    assert x['source']==train['sha'] and x['name']==new.label(stage)
    assert x['multiplier']==new.ratio(k) and x['gpu']==CARDS
    assert meta['train']==train
    assert train['age']==int(stage[-2:])*1000 and train.get('dataset','plain')==ARMS[stage[0]]
    assert not train['entropy_off']
    assert train['entropy_on']==(int(stage[-2:])-86)*1000
    return x


def prepare(root,stage,files):
    k=new.key(stage)
    lib=new
    path=lib.metadata(k)
    d=bound(path,files)
    m=stage
    again=lib.make(root,m,False)
    assert json.loads(json.dumps(again,allow_nan=False))==d
    name,other=new.native(stage)
    assert [other.device(name,s) for s in SEEDS]==CARDS
    orig,t=other.source(root,name)
    item=confirm(stage,d,t)
    assert digest(orig)==t['sha'] and item['sha']==digest(lib.endpoint(root,k))
    return lib.endpoint(root,k),item['sha'],files[path.name],t,d['inputs']


def inspect(root,a):
    assert a in ENDS
    files={}
    axes=[c+v for c in ARMS for v in ('N' if a==87 else 'NS')]
    codes={c:new.key(c+str(a)) for c in axes}
    paths={k:prepare(root,c+str(a),files) for c,k in codes.items()}
    assert len({x[1] for x in paths.values()})==len(axes)
    assert len({x[3]['sha'] for x in paths.values()})==2
    assert all(x[4]==next(iter(paths.values()))[4] for x in paths.values())
    native=bound(Path(f'pickLongPoint{a}.json'),files)
    verify(native)
    revisions=set()
    for t in ARMS:
        first=82
        actual=paths[codes[t+'N']][3]
        if a==88:
            assert actual==paths[codes[t+'S']][3]
        assert actual['dataset']==ARMS[t] and actual['age']==a*1000
        revisions.add(actual['code'])
        pilot=bound(Path(ARMS[t].capitalize()+f'GrowplainS{first}U36.json'),files,actual['pilot'])
        for ref in (PARENTS[ARMS[t]].capitalize(),):
            old=bound(Path(ref+f'GrowplainS{first}U36.json'),files)
            for f in ('initial','first','parent','reference','start','initial_lr','bank','sim'):
                assert pilot[f]==old[f],(first,f)
            compare(pilot['actions'],old['actions'],first,True,True)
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
    out=dict(order=names,codes=codes,multipliers={c:new.ratio(k) for c,k in codes.items()},at=a*1000,files=files,tasks=list(TASKS),slots=37530,trials=102400,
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

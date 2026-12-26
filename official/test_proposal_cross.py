"""Local-only fixture. No simulated model or panel is written."""
from copy import deepcopy
from hashlib import sha256
import json
import numpy as np
from pathlib import Path
from proposal_cross import AGES,KEYS,ARMS,HISTORY,read,counts,labels,primary,differences
from proposal_cross_stats import intervals,with_draw_metadata
from stream_note import match


def reject(fn):
    try:fn()
    except AssertionError:return
    raise AssertionError("unexpected pass")


def fixture(folder):
    log={}
    d=read(folder/'sprintFull80.json',log)
    assert log['sprintFull80.json']==HISTORY['sprintFull80.json']
    reject(lambda:read(folder/'sprintFull80.json',log))
    f=deepcopy(d)
    # Copy historic observations into the two other columns. Zero interaction is exact.
    for a in AGES:
        names=labels(a)
        for i in [0,1]:
            old,new=names[i],names[i+2]
            f['order'].append(new)
            h=sha256(('test:'+new).encode()).hexdigest()
            f['training'][new]={**f['training'][old],'sha':h}
            if a>76:
                f['training'][new]['parent']=f['training'][labels(76)[i+2]]['sha']
            f['totals'][new]={**d['totals'][old],'sha':h}
            for j,r in enumerate(f['records']):
                z=sha256(('test:'+new+str(j)).encode()).hexdigest()
                r['models'][new]={**r['models'][old],'record':z,'sha':h}
    f['stats']={'rows':{k.removeprefix('sprint_plain_'):v for k,v in d['stats']['items'].items()
                        if k.startswith('sprint_plain_')}}
    f['pairs']=d['pairs']['sprint_plain']
    y=counts(d,f)
    vals=y/1024.
    t=dict(counts=y.tolist(),delta=differences(vals).tolist(),arms=list(ARMS),
           **intervals(vals,np.repeat(vals[None],9,axis=0)))
    return d,f,t


def run(folder):
    d,f,t=fixture(folder)
    primary(t,d,f)
    stats=json.loads((folder/'fixedFull80.json').read_bytes())['stats']
    rows={k:v for k,v in stats.items() if k not in ('seed','reps','clusters')}
    reject(lambda:match(rows,stats))
    full=with_draw_metadata(rows)
    match(full,stats)
    reject(lambda:with_draw_metadata(full))
    for k,v in [('seed',1),('reps',1),('clusters',[1]*5)]:
        reject(lambda:match({**full,k:v},stats))
    wrong=deepcopy(full)
    wrong['rows']['slope']['se']+=.001
    reject(lambda:match(wrong,stats))
    assert t['defined']==0 and all(v['pp']==0. for v in t['rows'].values())
    bad=deepcopy(t)
    bad['rows']['change_shift']['pp']=1.
    reject(lambda:primary(bad,d,f))
    bad=deepcopy(t)
    bad['delta'][0][0]=1.
    reject(lambda:primary(bad,d,f))
    bad=deepcopy(f)
    bad['stats']['rows']['slope']['pp']+=.002
    reject(lambda:primary(t,d,bad))
    for age,key,val in [(74,'parent','f'*64),(79,'parent','d'*64),(80,'limit',39),
                        (77,'age',78000),(77,'entropy_off',1),(79,'rule','unknown')]:
        bad=deepcopy(f)
        bad['training'][labels(age)[-1]][key]=val
        reject(lambda:primary(t,d,bad))
    print('Historic 8/8 points, 3+3 summaries, identity, common parent and resume guards passed')


if __name__=='__main__':
    run(Path(__file__).resolve().parent)

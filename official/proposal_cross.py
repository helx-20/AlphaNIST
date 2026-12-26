"""Read all four matched curves from per-lane records. Retain the two original primary panels."""
from pathlib import Path
import sys,json
import numpy as np
import torch

import fixed_panel as fx
import sprint_panel as sp
from fixed_five import verify,STAMP
from proposal_cross_stats import analyze,ARMS,design,differences,KEYS
from proposal_cross_cost import extract,aggregate,GROUPS,NAMES
from stream_note import match
from state_risk import digest

HISTORY={'sprintFull80.json':'5f6ea3707863f4b9b915b37ef0e3d299c86e9479f15e348e4d869dbe2abd2b2f',
         'sprintLedgerS74U4000.json':'46f552993fd6ba75e21e2487992975bca1d56415d2ae4825324cf7c30f0dd115',
         'sprintLedgerS76U4000.json':'e26020a371a12d4c341d832247c3808560a7daeeb7ab3b295f7abb502f6b8d1b'}
AGES=fx.AGES
assert AGES==sp.AGES==tuple(range(73,81)) and GROUPS[2:]==(fx.PLAIN,fx.FORK)


def read(p,hashes):
    h=digest(p)
    assert h==HISTORY.get(p.name,h)
    assert p.name not in hashes
    hashes[p.name]=h
    return json.loads(p.read_bytes())


def replay(module,base,root):
    original,rows,slots=module.collect(root,AGES)
    assert verify(original)==verify(base)
    for key,value in json.loads(json.dumps(original,allow_nan=False)).items():
        if key=='files':
            for file,h in value.items():
                assert base[key][file]==h
        else:
            assert base[key]==value,key
    return rows,slots


def labels(i):
    return [(sp if j<2 else fx).label(k,i) for j,k in enumerate(GROUPS)]


def counts(d,f):
    assert verify(d)==verify(f)
    x=[]
    unique=set()
    names=[]
    for i in AGES:
        names.append(labels(i))
        history=[]
        heads=[]
        for j,k in enumerate(names[-1]):
            v=d if j<2 else f
            r=v['training'][k]
            assert r['age']==1000*i and r['entropy_off']==0
            assert r['sha']==v['totals'][k]['sha'] and r['sha'] not in unique
            if i<=76:
                heads.append(r['parent'])
            else:
                assert r['parent']==v['totals'][labels(76)[j]]['sha']
            if j%2:
                assert r['limit']==40 and r['rule']=='price'
            unique.add(r['sha'])
            history.append(v['totals'][k]['success'])
        assert (i>76 or len(set(heads))==1)
        x.append(history)
    assert len(unique)==32
    return np.array(x)


def primary(data,d,f):
    # Reconstruct both eight-point curves, including all three summaries.
    y=counts(d,f)
    assert y.tolist()==data['counts']
    assert data['arms']==list(ARMS) and list(data['rows'])==list(KEYS)
    assert np.allclose(data['delta'],differences(y/1024.),atol=1.e-11,rtol=0)
    for j,t in enumerate([d,f]):
        items=t['stats']['rows'] if j else t['stats']['items']
        p='' if j else 'sprint_plain_'
        a,b=y[:,2*j:2*j+2].T
        v=design(8)@((b-a)/1024.)
        for label,value in zip([*map(str,AGES),'mean','slope','shift'],v,strict=True):
            assert abs(items[p+label]['pp']-value)<1.e-10
            if label.isdigit():
                pairs=t['pairs'] if j else t['pairs']['sprint_plain']
                assert pairs[label]['clean']['net']==round(value*1024)
            if j and not label.isdigit():
                assert abs(value-d['stats']['items']['sprint_plain_'+label]['pp']-
                           data['rows']['change_'+label]['pp'])<1.e-10


def costs(folder,pins,d,f):
    result={}
    for seed,age in [(74,76),(76,80)]:
        h,k=[read(folder/f'{tag}LedgerS{seed}U4000.json',pins) for tag in ('sprint','fixed')]
        assert h['decision']==d['gate'] and k['gate']==f['gate']
        result[str(age)]=extract(h,k,seed)
        for j,m in enumerate(GROUPS):
            v=h['traffic']['groups'][m] if j<2 else k['arms'][m]
            row=(d if j<2 else f)['training'][labels(age)[j]]
            assert v['start']==row['parent']
            if j>=2:
                assert v['model']['sha']==row['sha']
    result['all']=aggregate(result['76'],result['80'])
    return result


def run(root,folder):
    torch.set_num_threads(2)
    pins={}
    d,f=[read(folder/(k+'Full80.json'),pins) for k in ('sprint','fixed')]
    y=counts(d,f)
    cost=costs(folder,pins,d,f)
    old,s=replay(sp,d,root)
    new,t=replay(fx,f,root)
    assert np.array_equal(s,t) and fx.paired(new,AGES)==f['pairs']
    x=np.stack([np.stack([(old if j<2 else new)[m,a]['clean'] for j,m in enumerate(GROUPS)],-1)
                for a in AGES],-2)
    assert np.array_equal(x.sum((0,1,2)),y)
    stats,control=analyze(x,s)
    match(control,f['stats'])
    primary(stats,d,f)
    return dict(files=pins,manifest=STAMP,ages=list(AGES),labels=[labels(a) for a in AGES],
                tasks=NAMES,statistics=stats,resources=cost)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=1,allow_nan=False))

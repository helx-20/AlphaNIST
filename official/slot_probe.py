"""Rebuild all 160 fixed-proposal records and align them with the dynamic experiment."""
from pathlib import Path
import json,sys
import numpy as np
import torch

import fixed_panel as native
import slot_scale as extra
import probe_panel as prior
from probe_note import verify_stats
from slot_probe_stats import analyze,ORDER,LEVELS,AGES,ARMS
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from state_risk import digest

FULL='fixedFull80.json'
CONTROL='probeScale76.json'
PIN='2a2956f201afa5c169ec02490c97576364859d5db252a0332a0ef055f1942ba0'
METHODS=(native.PLAIN,native.FORK)
KEYS=extra.ACTIVE
KEY={v:k for k,v in KEYS.items()}
assert len(KEY)==16 and AGES==native.AGES==prior.AGES
assert set(KEY)=={(m,t) for m in METHODS for t in AGES}
MARKERS=('SLOT_SCALE ',*prior.MARKERS)


def read(f,store):
    p=Path(f)
    assert digest(p)==digest(extra.HERE/p.name)==store.setdefault(p.name,digest(p))
    return json.loads(p.read_bytes())


def manifests(root,ref,files,stages=None):
    rows={}
    inputs=None
    own=extra.STAGES if stages is None else stages
    for stage in own:
        f=extra.metadata(stage)
        d=read(f,files)
        assert d==extra.make(root,stage,False)
        assert d['n']==9600 and d['stage']==stage and d['seeds']==list(extra.SEEDS)
        assert digest(Path(extra.__file__))==d['program'] and d['base']==extra.EVAL
        assert d['gate']==ref['gate']==extra.GATE
        for file,h in d['original'].items():
            assert h==ref['files'][file]
        if inputs is None:
            inputs=d['inputs']
        assert d['inputs']==inputs
        for key,y in d['models'].items():
            assert key not in rows and y['key']==key
            n=native.label(*KEYS[key])
            assert y['multiplier']==extra.MULT and y['name']==n and y['gpu']==extra.CARDS
            assert y['source']==ref['training'][n]['sha']==ref['totals'][n]['sha']
            path=extra.endpoint(root,key)
            assert y['sha']==digest(path)
            sign=f"SLOT_SCALE {key} evaluate.py {d['program']} {stage} {extra.MULT}"
            rows[key]=(path,y['sha'],files[f.name],sign)
    assert set(rows)=={k for s in own for k in extra.STAGES[s]}
    assert len({y[1] for y in rows.values()}|{ref['totals'][native.label(*KEYS[k])]['sha'] for k in rows})==2*len(rows)
    return rows


def confirm(lines,sign):
    assert [s for s in lines if s.startswith(MARKERS)]==[sign]


def scaled(root,rows,slots,ref):
    names=[KEY[m,t] for m in METHODS for t in AGES if KEY[m,t] in rows]
    assert len(names)==len(rows)
    actors={k:(k,rows[k][0]) for k in names}
    records=[]
    parts={k:[] for k in names}
    for i,(s,h) in enumerate(extra.BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==extra.SEEDS[i] and digest(folder/'bank.pt')==h
        rec,raw,ids=audit(folder,s,actors)
        np.testing.assert_array_equal(slots[i],ids)
        logs={}
        for key in names:
            path,sha,token,sign=rows[key]
            y=rec['models'][key]
            assert y['sha']==sha
            logs[key]=five_log('original',key,s,y,path,token,folder)
            assert logs[key]['gpu']==extra.CARDS[i]
            confirm(Path(f'five-{key}-{s}.log').read_text().splitlines(),sign)
            parts[key].append(lanes(folder/(key+'.json'),y,raw[key]))
        records.append(dict(**rec,logs=logs))
    report=dict(machine='original',order=names,manifest=STAMP,tasks=list(TASKS),
                slots=37530,trials=102400,devices=extra.CARDS,records=records,
                totals=summary(records,names),multiplier=extra.MULT)
    assert verify(report)==verify(ref)
    return report,{KEYS[k]:indicators(*np.stack(v,axis=1)) for k,v in parts.items()}


def control(root,slots,files):
    old=read(CONTROL,files)
    assert files[CONTROL]==PIN
    verify(old)
    counts=verify_stats(old['stats'])
    ref,_,_,d,ids,series=prior.collect(root)
    assert verify(d)==verify(old)==verify(ref)
    np.testing.assert_array_equal(slots,ids)
    assert json.loads(json.dumps(d,allow_nan=False))=={k:old[k] for k in d}
    assert old['files']==prior.FILES and old['gate']==ref['gate']
    for i,k in enumerate(prior.ORDER):
        for j,s in enumerate(prior.RESULTS):
            assert series[k][s].sum((0,2)).tolist()==counts[j,:,i].tolist()
    return old,series


def run(root):
    files={}
    ref=read(FULL,files)
    check=verify(ref)
    assert ref['ages']==list(AGES) and ref['gate']==extra.GATE and ref['stats']['family']==11
    d,real,slots=native.collect(root,AGES)
    check_slots(slots)
    for a in AGES:
        f=native.reference(a)
        single=extra.point(a)
        d['files'][f.name]=digest(f)
        assert single['pairs'][str(a)]==ref['pairs'][str(a)]
    assert json.loads(json.dumps(d,allow_nan=False))=={k:v for k,v in ref.items() if k not in ('pairs','stats')}
    specs=manifests(root,ref,files)
    report,other=scaled(root,specs,slots,ref)
    old,series=control(root,slots,files)
    assert check==verify(report)==verify(old)
    raw={}
    for arm,m,q in zip(ARMS,METHODS,('plain','sprint'),strict=True):
        for t in AGES:
            for mode,cols in zip(LEVELS[:2],(real,other),strict=True):
                raw['fixed',mode,arm,t]=cols[m,t]
                raw['dynamic',mode,arm,t]=series[mode,q,t]
    stats=analyze(raw,slots,old['stats']['primary'])
    counts=np.asarray(stats['counts'])
    for i,(table,mode,arm,t) in enumerate(ORDER):
        if table!='fixed':
            continue
        m=METHODS[ARMS.index(arm)]
        row=ref['totals'][native.label(m,t)] if mode=='native' else report['totals'][KEY[m,t]]
        for j,c in enumerate(('by_task','safety','timeout')):
            assert counts[j,:,i].tolist()==row[c]
    for j,a in enumerate(AGES):
        np.testing.assert_allclose(stats['overview']['fixed_overall_native']['series'][j],
                                   ref['stats']['rows'][str(a)]['pp'],rtol=0,atol=1.e-10)
    return dict(**report,files=files,gate=ref['gate'],stats=stats)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))

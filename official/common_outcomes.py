"""Re-audit the common 69k execution scales and the native paths on the fixed banks."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from common_scale import ARMS,AGES,GPU,checkpoint,name,make
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,SEEDS,verify
from global_suite import lanes
from long_panel import indicators
from matched_outcomes import OFF,PLAIN,PO,pinned,PROOF
from open_trend import identity
from rank_sensitivity import draw_by_task
from replica_metric import check_slots
from state_risk import digest

HISTORY='22ddc86775ca6f8a4509074b15c3ee31cfaeed4529a0daa8c8ff12d3b3150864'
TYPES=('clean','safety','timeout','by100')


def tags(a):
    assert type(a) is int and a in (69,*AGES)
    if a==69:
        return ((OFF,PLAIN),(OFF,PO))
    return (tuple(identity(m,a)[1] for m in ARMS.values()),tuple(name(c,a) for c in ARMS))


def design(end):
    assert end in AGES and type(end) is int
    ages=(69,)+tuple(a for a in AGES if a<=end)
    rules={}
    def diff(a,b):
        out=dict(a)
        for k,v in b.items():
            out[k]=out.get(k,0)-v
        return {k:v for k,v in out.items() if v}
    def pair(a,b):
        return {a:1,b:-1}
    for a in ages:
        native,common=tags(a)
        for tag,(o,p) in zip(('native','common'),(native,common),strict=True):
            rules[f'{tag}_gap_{a}']=pair(p,o)
        for m,n,c in zip(ARMS.values(),native,common,strict=True):
            if n!=c:
                rules[f'fixed_minus_native_{m}_{a}']=pair(c,n)
        rules[f'gap_shift_{a}']=diff(rules[f'common_gap_{a}'],rules[f'native_gap_{a}'])
    for a in ages:
        for b in ages:
            if b<=a:
                continue
            u=f'{a}_{b}'
            for j,tag in enumerate(('native','common')):
                for k,m in enumerate(ARMS.values()):
                    rules[f'{tag}_{m}_{u}']=pair(tags(b)[j][k],tags(a)[j][k])
                rules[f'{tag}_gap_change_{u}']=diff(rules[f'{tag}_gap_{b}'],rules[f'{tag}_gap_{a}'])
            for m in (*ARMS.values(),'gap_change'):
                rules[f'composition_{m}_{u}']=diff(rules[f'common_{m}_{u}'],rules[f'native_{m}_{u}'])
    cols=list(dict.fromkeys(k for a in ages for row in tags(a) for k in row))
    assert len(cols)==4*len(ages)-1
    for r in rules.values():
        assert set(r)<=set(cols) and set(r.values())=={-1,1} and sum(r.values())==0
    return ages,cols,rules


def source(root,m,a):
    if m==OFF:
        from stride_source import source as get
    elif a==72:
        from reach_source import source as get
    else:
        from steady_source import source as get
    stem,k,_=identity(m,a)
    path=Path(stem+'.json')
    old=json.loads(path.read_bytes())
    actor,record=get(root,k)
    assert record==old['training'][k] and record['sha']==digest(actor)
    assert record['age']==a*1000 and record['entropy_off']==0 and old['at']==record['age']
    return old,actor,record['log'],digest(path)


def collect(root,end):
    ages,cols,rules=design(end)
    prior=Path('match77full.json')
    assert digest(prior)==HISTORY
    history=json.loads(prior.read_bytes())
    assert history['small'] and history['source']==PROOF
    manifest=verify(history)
    archive,old,snap=pinned(root,False)
    inputs={prior.name:HISTORY}
    models={}
    hashes={}
    refs={}
    devices={}
    train={}
    for m in (OFF,PLAIN,PO):
        stem,actor=archive[m]
        models[m]=(stem,actor)
        hashes[m]=history['totals'][m]['sha']
        train[m]=old[m]['training'][stem]['log'] if m!=PO else PROOF
        refs[m]=history
        devices[m]=GPU[OFF if m==OFF else PLAIN]
    assert snap['models'][PO]['sha']==hashes[PO]
    for a in ages[1:]:
        path=Path(f'commonJobs{a}.json')
        plan=json.loads(path.read_bytes())
        assert plan==make(root,a,False) and plan['n']==9600 and plan['age']==a
        assert plan['reference']['sha']==hashes[OFF]
        inputs[path.name]=digest(path)
        for c,m in ARMS.items():
            stem,n,_=identity(m,a)
            prev,actor,h,f=source(root,m,a)
            assert verify(prev)==manifest
            inputs[stem+'.json']=f
            models[n]=(n,actor)
            train[n]=h
            devices[n]=GPU[m]
            refs[n]=prev
            hashes[n]=prev['totals'][n]['sha']
            k=name(c,a)
            z=plan['models'][k]
            assert z['source_mean']==hashes[n] and z['source_scale']==hashes[OFF]
            assert z['gpu']==GPU[m] and z['base']['key']==n
            models[k]=(k,checkpoint(root,k,a))
            train[k]=digest(path)
            devices[k]=GPU[m]
            hashes[k]=z['sha']
    assert set(models)==set(cols) and len(set(hashes.values()))==len(cols)
    panels={m:[] for m in cols}
    records=[]
    slots=[]
    for i,seed in enumerate(SEEDS):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==BANKS[seed]
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for m in cols:
            stem,actor=models[m]
            row=rec['models'][m]
            assert row['sha']==hashes[m]
            logs[m]=five_log('original',stem,seed,row,actor,train[m],folder)
            assert logs[m]['gpu']==devices[m][i]
            if m in refs:
                ref=refs[m]['records'][i]
                assert logs[m]==ref['logs'][m] and row==ref['models'][m]
            panels[m].append(lanes(folder/(stem+'.json'),row,raw[m]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    slots=np.stack(slots)
    check_slots(slots)
    d=dict(machine='original',ages=list(ages),order=cols,reference=hashes[OFF],inputs=inputs,
           records=records,manifest=STAMP,trials=102400,slots=37530,tasks=list(TASKS),
           totals=summary(records,cols),devices=devices)
    assert verify(d)==manifest
    for m,r in refs.items():
        assert d['totals'][m]==r['totals'][m]
    data={k:indicators(*np.stack(y,axis=1)) for k,y in panels.items()}
    for k,row in d['totals'].items():
        assert row['by_task']==data[k]['clean'].sum((0,2)).tolist()
    return d,data,slots,rules


def analyze(data,slots,rules,reps):
    names=list(data)
    assert set(names)=={k for r in rules.values() for k in r}
    weights=np.array([[r.get(k,0) for r in rules.values()] for k in names],dtype=np.int16)
    assert np.all(weights.sum(0)==0)
    rows={k:dict(coefficients=r) for k,r in rules.items()}
    for field in TYPES:
        y=np.stack([data[k][field] for k in names],axis=-1)
        assert y.shape[:-1]==slots.shape and y.dtype==np.bool_
        changes=y.astype(np.int16)@weights
        for i,key in enumerate(rows):
            x=changes[...,i]
            rows[key][field]=dict(net=int(x.sum()),by_task=x.sum((0,2)).tolist(),by_bank=x.sum((1,2)).tolist())
        if field!='clean':
            continue
        point=changes.mean((0,1,2))*100.
        boot=draw_by_task(y,slots,reps).mean(0)@weights
        se=boot.std(0,ddof=1)
        assert np.all(se>1.e-11)
        q=float(np.percentile(np.abs((boot-point)/se).max(1),95))
        for i,k in enumerate(rows):
            delta=se[i]*q
            c=rows[k][field]
            c.update(pp=float(point[i]),se=float(se[i]),single=np.percentile(boot[:,i],[2.5,97.5]).tolist(),
                     joint=[float(point[i]-delta),float(point[i]+delta)])
            assert abs(c['net']/slots.size*100-c['pp'])<1.e-10
    for r in rows.values():
        for key in ('net','by_task','by_bank'):
            assert not np.asarray(sum(np.asarray(r[z][key]) for z in TYPES[:3])).any()
    return dict(contrasts=rows,draws=reps,seed=7341,multiplier=q,family=len(rows))


def run(root,end):
    d,panel,slots,rules=collect(root,end)
    result=analyze(panel,slots,rules,5000)
    assert result['contrasts']['common_gap_69']['clean']['net']==383
    assert result['contrasts']['native_gap_69']['clean']['net']==142
    if end==76:
        p=Path('commonPath72.json')
        old=json.loads(p.read_bytes())
        assert verify(old)==verify(d)
        for k,r in old['contrasts'].items():
            now=result['contrasts'][k]
            assert r['coefficients']==now['coefficients']
            for field in TYPES:
                for item in ('net','by_task','by_bank'):
                    assert r[field][item]==now[field][item]
            np.testing.assert_allclose(r['clean']['single'],now['clean']['single'],rtol=0,atol=1.e-10)
        d['inputs'][p.name]=digest(p)
    return dict(**d,**result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,indent=2))

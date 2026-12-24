"""Paired slot analysis of the four-worker mechanism control from GP72."""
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
from long_panel import indicators
import quad_source as quad
from replica_metric import check_slots
from renew_stats import AGES,LINEAR,STAT
from rank_sensitivity import draw_by_task
import steady_source as steady


ARMS=('plain','quad')


def verifier(m):
    assert m in ARMS
    return steady if m=='plain' else quad


def label(m,a):
    assert type(a) is int and a in AGES
    return verifier(m).key(72,m,a)


def check_sources(train,arms,ages):
    assert tuple(arms)==ARMS and tuple(ages) in (AGES,*[(a,) for a in AGES])
    assert list(train)==[label(m,a) for a in ages for m in arms]
    assert len(set(d['sha'] for d in train.values()))==len(train)
    ref=train[label('plain',ages[0])]
    assert len(ref['initial'])==len(ref['first'])==2
    for a in ages:
        for m in arms:
            r=train[label(m,a)]
            assert r['age']==a*1000 and r['entropy_on']==1000*(a-72) and r['entropy_off']==0
            assert [v['at'] for v in r['changes']]==[k for k in (64000,128000) if k<=32000*(a-72)]
            for k in ('parent','receipt'):
                assert r[k]==ref[k]
            for k in ('initial','first'):
                assert len(r[k])==(2 if m=='plain' else 4) and r[k][:2]==ref[k]
                assert r[k]==train[label(m,ages[0])][k]
            if m=='quad':
                h=r['quad']
                assert h['updates']==(a-72)*1000 and h['ranks']==4 and h['steps']==524288*h['updates']
                assert len(r['actions'])==4 and r['actions']==train[label(m,ages[0])]['actions']
            assert r['pilot']==train[label(m,ages[0])]['pilot']


def collect(root,arms,ages):
    src={label(m,a):verifier(m).source(root,label(m,a)) for a in ages for m in arms}
    train={n:i for n,(_,i) in src.items()}
    check_sources(train,arms,ages)
    names=list(src)
    models={n:(n,p) for n,(p,_) in src.items()}
    data={n:[] for n in names}
    slots=[]
    records=[]
    for i,(seed,stamp) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(seed)
        assert quad.digest(folder/'bank.pt')==stamp
        rec,raw,slot=audit(folder,seed,models)
        logs={}
        for n in names:
            row=rec['models'][n]
            assert row['sha']==train[n]['sha']
            logs[n]=five_log('original',n,seed,row,src[n][0],train[n]['log'],folder)
            oracle=steady if n.startswith('s') else quad
            assert logs[n]['gpu']==oracle.device(n,seed)==(0,0,1,0,1)[i]
            data[n].append(lanes(folder/(n+'.json'),row,raw[n]))
        records.append(dict(**rec,logs=logs))
        slots.append(slot)
    d=dict(machine='original',start=72000,ages=list(ages),arms=list(arms),order=names,
           tasks=list(TASKS),trials=102400,slots=37530,manifest=STAMP,records=records,
           training=train,totals=summary(records,names))
    verify(d)
    refs={}
    for a in ages:
        path=Path(f'steady76plain{a}.json')
        base=json.loads(path.read_bytes())
        same(d,base,[label('plain',a)])
        refs[path.name]=quad.digest(path)
    d['control_reports']=refs
    panel={n:indicators(*np.stack(v,axis=1)) for n,v in data.items()}
    slots=np.stack(slots)
    check_slots(slots)
    for n,z in panel.items():
        for k,col in [('clean','by_task'),('safety','safety'),('timeout','timeout')]:
            assert z[k].sum((0,2)).tolist()==d['totals'][n][col]
    return d,panel,slots


def pair(a,b):
    out={}
    for k in ('clean','safety','timeout','by100'):
        delta=a[k].astype(np.int8)-b[k].astype(np.int8)
        out[k]=dict(net=int(delta.sum()),increases=int((delta>0).sum()),decreases=int((delta<0).sum()),
                    by_task=delta.sum((0,2)).tolist(),by_bank=delta.sum((1,2)).tolist())
    for l in ('by_task','by_bank','net'):
        assert not np.asarray(sum(np.asarray(out[q][l]) for q in ('clean','safety','timeout'))).any()
    return out


def analyze(y,slots,reps=5000):
    """Use the same resampled slot multiplicities for both models and all four checkpoints."""
    assert y.dtype==np.bool_ and y.shape==(*slots.shape,2,4) and slots.shape[:2]==(5,5)
    delta=y[...,1,:].astype(np.int8)-y[...,0,:].astype(np.int8)
    tasks=delta.mean((0,2))*100. @ LINEAR.T
    point=tasks.mean(0)
    boot=draw_by_task(delta,slots,reps).mean(0) @ LINEAR.T
    se=boot.std(0,ddof=1)
    assert np.all(se>1.e-11) and np.isfinite(boot).all()
    q_scaled=float(np.percentile(np.abs((boot-point)/se).max(1),95))
    assert q_scaled>0
    limits=np.percentile(boot,[2.5,97.5],axis=0)
    diff=se*q_scaled
    stats={k:dict(pp=float(point[j]),se=float(se[j]),single=limits[:,j].tolist(),
                  joint=[float(point[j]-diff[j]),float(point[j]+diff[j])],by_task=tasks[:,j].tolist())
           for j,k in enumerate(STAT)}
    stats['endpoint_per_thousand']={k:(np.asarray(v)/4).tolist() for k,v in stats['76'].items()}
    return dict(labels=STAT,replicates=reps,seed=7341,family=7,multiplier=q_scaled,stats=stats,
                positive_average=bool(limits[0,4]>0),positive_all=bool(((point-diff)[4:]>0).all()))


def run(root,ages=AGES):
    d,panel,slots=collect(root,ARMS,ages)
    key='quad_minus_plain'
    d['pairs']={key:{str(a):pair(panel[label('quad',a)],panel[label('plain',a)]) for a in ages}}
    if ages==AGES:
        y=np.stack([panel[label(m,a)]['clean'] for m in ARMS for a in ages],-1)
        z=analyze(y.reshape(*slots.shape,2,4),slots)
        d['simultaneous']=z
        inputs={}
        for a in ages:
            path=Path(f'renewquad{a}.json')
            ref=json.loads(path.read_bytes())
            same(d,ref,[label(m,a) for m in ARMS])
            v=d['pairs'][key][str(a)]
            assert ref['pairs'][key][str(a)]==v
            inputs[path.name]=quad.digest(path)
            stat=z['stats'][str(a)]
            assert abs(v['clean']['net']/1024.-stat['pp'])<1.e-10
            np.testing.assert_allclose(np.asarray(v['clean']['by_task'])/204.8,stat['by_task'],atol=1.e-10,rtol=0)
        d['point_reports']=inputs
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==4 and sys.argv[2]=='quad'
    ages=AGES if sys.argv[3]=='all' else (int(sys.argv[3]),)
    print(json.dumps(run(Path(sys.argv[1]),ages),allow_nan=False,indent=2))

"""Frozen 8741 contrasts with shared starts and action noise. Never used to rank methods."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from development_pairs import estimate
from five import TASKS
from five_report import summarize
from joint_tape import read_case,tape,unpack
from policy_probe import ARMS,RECIPES,STD,originals,package
from search_scoring import batch
from state_risk import load,digest
from wrist_replay import BANK,SOURCE


FIELDS=('seed','slots','lane','names','tag','task','initial','start_xy_z_tilt')
FIXED_SCALE=('early','p56','middle','p58','end')
MEASURES=('clean','by100','safety','timeout')


def alignment(rows,control):
    assert len(rows)==len(control)==8
    for i,(row,q) in enumerate(zip(rows,control,strict=True)):
        assert row['seed']==8741+i
        for field in FIELDS:
            assert row[field]==q[field],(field,i)
        assert row['factor']==.9
        unpack(row)


def read_probe(root,arm,case,control):
    path,sha,_,folder,key,plan=package(root,arm,case)
    origin=folder/'observations.json'
    doc=json.loads(origin.read_bytes())
    assert doc['diagnostic']=='full' and doc['source']==SOURCE and doc['model_key']==key
    z=doc['observations']
    assert z['bank']==BANK and z['info']==load(root/'fiveBanks'/'8741'/'bank.pt')['info']
    assert z['quick_per_task']==4096 and z['horizon_steps']==375
    summarize(z)
    rows=z['trials']
    alignment(rows,control)
    for r in rows:
        assert r['intervention']['case']=='full' and r['sha']==sha and r['model']==path.name
    return dict(record=digest(origin),model=sha,recipe=plan),rows,key,load(path)['actor_state_dict'][STD]


def noise_match(a,b,s,t):
    """Bound roundoff in (rounded action - mean) / scale, separately for every draw."""
    assert torch.equal(a['bound'],b['bound']) and s.shape==t.shape==(8,)
    assert (s>0).all() and (t>0).all()
    assert a['raw'].shape==b['raw'].shape==a['noise'].shape==b['noise'].shape
    assert all(x[k].dtype==torch.float32 for x in (a,b) for k in ('raw','noise'))
    err=(a['noise']-b['noise']).abs()
    tol=(a['raw'].abs()/s+b['raw'].abs()/t+a['noise'].abs()+b['noise'].abs()+1.)*(4.*torch.finfo(torch.float32).eps)
    assert torch.isfinite(tol).all() and (err<=tol).all()
    return dict(n=err.numel(),max_abs=float(err.max()),max_relative_to_bound=float((err/tol).max()))


def compare_tapes(root,k,case,rows,scale,ref_key,control,ref_scale):
    parts=[]
    for r,c in zip(rows,control,strict=True):
        a=tape(root,k,case,r)
        b=tape(root,ref_key,'full',c)
        parts.append(noise_match(a,b,scale,ref_scale))
    assert sum(p['n'] for p in parts)==8*375*2560*8
    return dict(n=sum(p['n'] for p in parts),max_abs=max(p['max_abs'] for p in parts),
                max_relative_to_bound=max(p['max_relative_to_bound'] for p in parts))


def outcomes(rows):
    data=[unpack(r) for r in rows]
    cat=batch([d['category'].tolist() for d in data])[None]
    end=batch([d['length'].tolist() for d in data])[None]
    clean=cat==0
    return dict(clean=clean,by100=clean&(end<=100),safety=cat==1,timeout=cat==2)


def plan(repeat=False):
    a,b=('start_repeat','end_repeat') if repeat else ('start','end')
    return {
        'end_minus_start':{b:1,a:-1},
        'scale_change_at55':{'early':1,a:-1},
        'scale_change_at59':{b:1,'late':-1},
        'mean_change_at55scale':{'late':1,a:-1},
        'mean_change_at59scale':{b:1,'early':-1},
        'interaction':{b:1,a:1,'early':-1,'late':-1},
        'average_minus_middle':{'average':1,'middle':-1},
        'average_minus_end':{'average':1,b:-1},
        'average_minus_single_mean':{'average':5,**{k:-1 for k in (*FIXED_SCALE[:-1],b)}}}


def score(values,ids,repeat=False,reps=5000):
    specs=plan(repeat)
    out=estimate(values,ids,specs,reps)
    for k,row in out.items():
        divisor=5 if k=='average_minus_single_mean' else 1
        row['divisor']=divisor
        if divisor!=1:
            for m in (*TASKS,'macro','other_four'):
                row[m]['pp']/=divisor
                row[m]['interval']=[q/divisor for q in row[m]['interval']]
            for m in ('by_task','by_bank'):
                row[m]=[q/divisor for q in row[m]]
            row['net']/=divisor
        target=sum(c*values[name].mean() for name,c in row['coefficients'].items())/divisor
        assert abs(target*100.-row['macro']['pp'])<1.e-9
        assert abs(row['net']-target*ids.size)<1.e-8
    return out


def display(values):
    return {k:dict(n=int(x.sum()),by_task=x.sum((0,2)).tolist()) for k,x in values.items()}


def analyze(root,arm):
    actors,evidence=originals(arm)
    controls={'end':(59,'full'),'start':(55,'full'),'start_repeat':(55,'repeat'),'end_repeat':(59,'repeat')}
    proof={}
    values={}
    for name,(yr,case) in controls.items():
        k=arm+str(yr)
        record,rows=read_case(root,k,case)
        assert record['model']==evidence['checkpoints'][str(yr)]
        if name=='end':
            base,basekey,basestd=rows,k,actors[yr][STD]
            ids=batch([r['slots'] for r in base])[None]
        else:
            alignment(rows,base)
            record['draws']=compare_tapes(root,k,case,rows,actors[yr][STD],basekey,base,basestd)
        proof[name]=record
        values[name]=outcomes(rows)
    for case in RECIPES:
        record,rows,k,std=read_probe(root,arm,case,base)
        assert record['recipe']['inputs']==evidence
        record['draws']=compare_tapes(root,k,'full',rows,std,basekey,base,basestd)
        proof[case]=record
        values[case]=outcomes(rows)
    assert len({q['record'] for q in proof.values()})==10
    assert len({q['model'] for q in proof.values()})==8
    estimates={}
    for version,repeat in [('full',False),('repeat',True)]:
        estimates[version]={m:score({k:v[m] for k,v in values.items()},ids,repeat) for m in MEASURES}
        for k in estimates[version]['clean']:
            assert abs(sum(estimates[version][m][k]['net'] for m in ('clean','safety','timeout')))<1.e-8
    return dict(proof=proof,counts={name:display(v) for name,v in values.items()},contrasts=estimates,
                slots=[len(np.unique(x)) for x in ids[0]],initial=[x['initial'] for x in base])


def check(root,arm,case):
    _,control=read_case(root,arm+'59','full')
    proof,rows,k,std=read_probe(root,arm,case,control)
    actors,_=originals(arm)
    result=compare_tapes(root,k,'full',rows,std,arm+'59',control,actors[59][STD])
    print('PROBE_CHECK',k,proof['record'],result,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==4:
        check(root,*sys.argv[2:])
    else:
        assert len(sys.argv)==2
        reports={a:analyze(root,a) for a in ARMS}
        for field in ('initial','slots'):
            assert reports['plain'][field]==reports['fixed'][field]
        print(json.dumps(dict(diagnostic='policy_probe_8741',bank=BANK,source=SOURCE,tasks=TASKS,
                              n=20480,bootstrap_reps=5000,arms=reports),indent=2,allow_nan=False))

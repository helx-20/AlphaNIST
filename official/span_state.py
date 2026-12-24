"""Validate each official endpoint using only the corresponding log prefix and the run inputs."""
from ast import literal_eval
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

from adaptive_audit import rows,partition
from span_restore import BASE,OPEN,PARENT,SEEDS,SIM,SOURCE,START_LR,entropy,stem
from light_report import checkpoint
from state_risk import digest,load

TRAIN='981acb3416e6c8e33ef1d9abf23be65a5621470d'
AGES=tuple(range(60000,69001,1000))
PILOT=36
UPDATES=10000


def spec(age):
    assert age==BASE+PILOT or age in AGES
    n=PILOT if age==BASE+PILOT else UPDATES
    return stem(n),n


def cut(raw,age):
    spec(age)
    t=(age-BASE)*32
    end,=re.finditer(rb'(?m)^VERIFIED [^ \r\n]+ '+str(t).encode()+rb' [0-9]+\n',raw)
    return raw[:end.end()]


def verified(log,age):
    p=Path(cut(log.read_bytes(),age).splitlines()[-1].split()[1].decode())
    assert p.name==f'model_{age}.pt'
    return p


def confirm_model(path,age,lr):
    result=checkpoint(path,age-53000,.006)
    assert path.name==f'model_{age}.pt'
    assert 'init_at_random_ep_len: true' in (path.parent/'params'/'agent.yaml').read_text().splitlines()
    o=load(path)['optimizer_state_dict']
    assert [g['lr'] for g in o['param_groups']]==[lr]
    assert all(torch.isfinite(t).all() for v in o['state'].values() for t in v.values() if torch.is_tensor(t))
    return result


def initial(first,seed):
    assert first['seed']==seed and first['lr']==START_LR and first['model']==PARENT
    assert first['observations']==9961603072 and first['adam']==1180020
    assert first['completed']==first['missing']==0 and first['rates']==[0.,0.]
    for k in ('min_age','max_age','nonzero','distinct','completed','missing','seed','observations','adam'):
        assert type(first[k]) is int
    for k in ('first','catalog'):
        assert len(first[k])==5 and all(type(v) is int and v>=0 for v in first[k])
    assert min(first['catalog'])>0
    assert sum(first['first'])==4096 and sum(first['catalog'])==8192
    assert 0<=first['min_age']<first['max_age']<350 and 0<first['nonzero']<=4096
    assert (first['min_age']>0)==(first['nonzero']==4096)
    assert 0<first['distinct']<=4096
    assert sum(min(a,b) for a,b in zip(first['first'],first['catalog']))>=first['distinct']
    assert sum(v>0 for v in first['first'])<=first['distinct']
    assert all(len(bytes.fromhex(first[k]))==32 for k in ('bank','slots','age'))


def steps(records,seen,n):
    audits=rows(records,'AUDIT')
    assert len(audits)==seen
    counts=[]
    lrs=[]
    for i,x in enumerate(audits,1):
        t,rest=x.split(' ',1)
        assert int(t)==i*32
        q,rate=rest.split(' lr ')
        counts.append(literal_eval(q))
        lrs.append(float(rate))
    a=np.asarray(counts)
    assert a.shape==(seen,5) and a.dtype.kind in 'iu' and a.min()>=0 and (np.diff(a,axis=0)>=0).all()
    assert not a[:,[0,4]].any() and lrs[0]==START_LR
    trace=[x.split() for x in rows(records,'LONG_STEP')]
    assert len(trace)==2*seen
    rates=None
    for seed in SEEDS:
        part=[r for r in trace if r[0]==str(seed)]
        assert len(part)==seen and all(len(x)==5 for x in part)
        assert [int(r[1]) for r in part]==list(range(1,seen+1))
        assert [float(r[2]) for r in part]==[entropy(n,i) for i in range(1,seen+1)]
        before=[float(r[3]) for r in part]
        after=[float(r[4]) for r in part]
        assert lrs==before==[START_LR]+after[:-1]
        assert all(9.9999997e-6<=x<=.010001 for x in after)
        if rates is not None:
            assert after==rates
        rates=after
    return a,rates


def trace(raw,age):
    name,n=spec(age)
    assert raw==cut(raw,age)
    log=raw.decode().splitlines()
    assert not any('SOLVER_FAULT' in x or x.startswith(('Traceback','AssertionError','RuntimeError')) for x in log)
    get=lambda k:rows(log,k)
    h,=get('HOST_RUN')
    label,g,f,sim,code=h.split()
    assert label==name and (sim,code)==(SIM,TRAIN) and int(g) in (0,2,4,6) and int(f)==int(g)+1
    assert get('CAP')==['0.0']*2 and len(get('FIVE_OFFICIAL'))==2
    assert all('success_reward' in t and 'weight=25.0' in t for t in get('FIVE_OFFICIAL'))
    a,b=get('CONTINUE')
    assert a==b and a.split()[1:]==['next','59001','lr',str(START_LR),'fresh','reset','statistics']
    assert Path(a.split()[0]).parts[-2:]==('adaptiveParent_five_4096_0','model_59000.pt')
    assert not any(get(k) for k in ('RISK_START','TARGET_START','SEARCH_START','LIGHT_START','PPO_REDUCTION',
                                    'SPLIT_FINAL','RISK_TRACE','RISK_SUPPORT','POOL_START','FLOW_READY'))
    assert sorted(get('LONG_PARENT'))==[f'{s} {PARENT} 59000 1180020 9961603072 {START_LR}' for s in SEEDS]
    assert sorted(get('SAMPLER'))==[f'{s} BalancedVariantScore 5 7' for s in SEEDS]
    first=sorted(map(json.loads,get('ADAPTIVE_FIRST')),key=lambda x:x['seed'])
    for s,x in zip(SEEDS,first,strict=True):
        initial(x,s)
    assert all(first[0][k]!=first[1][k] for k in ('bank','slots','age'))
    verdict,file,tick,stop=log[-1].split()
    used=age-BASE
    tick,stop=int(tick),int(stop)
    p=Path(file)
    assert verdict=='VERIFIED' and tick==used*32 and tick<=stop<=tick+352
    assert p.name==f'model_{age}.pt' and p.parent.name.endswith('_five_4096_0')
    assert p.parent.parts[-5:-1]==(name,'logs','rsl_rl','nist')
    assert get('STAGED').count(f'{p} {tick}')==1
    seen=stop//32-1 if used<n else used
    if used<n:
        assert used<=seen<n and stop%32==0 and not get('TRAIN_END')
    counts,rates=steps(log,seen,n)
    if used==n:
        assert get('TRAIN_END')==[f'{tick} {counts[-1].tolist()}']
    windows=partition(log,seen)
    for w in windows:
        w['at']+=5000
    total=dict(steps=tick*8192,done=int(counts[used-1,1]))
    if windows:
        assert len(windows)==used//100
        a=np.asarray([v['by_task'] for v in windows])
        assert np.array_equal(a[:,:,1].sum(axis=1).cumsum(),counts[99::100,1])
        ticks,done,clean,safety,_=a.sum((0,1)).tolist()
        assert ticks==total['steps'] and done==total['done']
        total.update(clean=clean,safety=safety,timeout=done-clean-safety)
    return dict(stem=name,code=TRAIN,sim=SIM,parent=PARENT,parent_report=SOURCE,age=age,seeds=list(SEEDS),
                entropy_on=min(used,OPEN[n]),entropy_off=max(0,used-OPEN[n]),verified_at=stop,
                solver_faults=0,log=sha256(raw).hexdigest(),lr=rates[used-1],lr_min=min(rates[:used]),
                lr_max=max(rates[:used]),first=first,total=total,windows=windows)

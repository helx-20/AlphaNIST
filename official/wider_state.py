"""Validate the uniform extension at each released prefix without inspecting future records."""
from ast import literal_eval
from hashlib import sha256
from pathlib import Path

import numpy as np

import re
from wider_plan import AGES,LR,NAME,SEEDS,SOURCE,START,TABLE,RATIO,PILOT,UPDATES
from grow_state import SIM,BANK,REFERENCE,MATERIAL,rollout,valid_sha
from light_report import progress

TRAIN='ad9a031bfe3bdecb32bbed076b3de21d63e95f2c'


def ident(age):
    assert age in AGES or age==64000+PILOT
    n=PILOT if age==64000+PILOT else UPDATES
    return f'SearchFlatplainS70U{n}',n


def cut(raw,age):
    assert age in AGES or age==64000+PILOT
    t=(age-64000)*32
    match,=re.finditer(rb'(?m)^VERIFIED [^ \r\n]+ '+str(t).encode()+rb' [0-9]+\n',raw)
    return raw[:match.end()]


def verified(log,age):
    path=Path(cut(log.read_bytes(),age).splitlines()[-1].split()[1].decode())
    assert path.name==f'model_{age}.pt'
    return path


def trace(raw,age,pilot):
    tag,n=ident(age)
    step=age-64000
    ticks=32*step
    assert cut(raw,age)==raw
    lines=raw.decode().splitlines()
    def find(key):
        return [x for x in lines if x.startswith(key+' ')]
    assert not any('SOLVER_FAULT' in x or x.startswith((
        'RuntimeError','Traceback','AssertionError','FIVE_FAILURE ','HISTORY_READY ','FLOW_',
        'GROW_SCORE ','GROW_TABLE ','CAUSE_START ','TEMPORAL ','SPLIT_FINAL ','LIGHT_TREE ')) for x in lines)
    header,=find('HOST_RUN')
    _,run,g,h,sim,code=header.split()
    assert tag==run and int(g) in (0,2,4,6) and int(h)==int(g)+1 and sim==SIM and code==TRAIN
    assert find('CAP')==['CAP 0.0']*2 and len(find('FIVE_OFFICIAL'))==2
    assert all('success_reward' in x and 'weight=25.0' in x for x in find('FIVE_OFFICIAL'))
    a,b=find('CONTINUE')
    parent=Path(a.split()[1])
    assert parent.name=='model_64000.pt' and parent.parent.parents[3].name==SOURCE
    assert a==b==f'CONTINUE {parent} next 64001 lr {LR} fresh reset statistics'
    verdict,path,at,last=lines[-1].split()
    p=Path(path)
    assert verdict=='VERIFIED' and int(at)==ticks and p.name==f'model_{age}.pt'
    assert p.parent.name.endswith('_five_4096_0') and p.parent.parents[3].name==tag
    assert p.parent.parts[-4:-1]==('logs','rsl_rl','nist')
    assert lines.count(f'STAGED {path} {ticks}')==1
    last=int(last)
    assert ticks<=last<=ticks+352 and (step==n or last%32==0)
    seen=last//32-1 if step<n else n
    if step<n:
        assert step<=seen<n and not find('TRAIN_END') and not find('HISTORY_END')
    audits=[x.split(' lr ') for x in find('AUDIT')]
    assert [int(x.split()[1]) for x,_ in audits]==list(range(32,seen*32+1,32))
    counts=np.asarray([literal_eval(x.split(' ',2)[2]) for x,_ in audits])
    assert counts.shape==(seen,5) and counts.dtype.kind in 'iu' and counts.min()>=0
    assert not counts[:,[0,4]].any() and (np.diff(counts,axis=0)>=0).all()
    history=[]
    if step==n:
        assert find('TRAIN_END')==[f'TRAIN_END {ticks} {counts[-1].tolist()}']
        ends=sorted(x.split() for x in find('HISTORY_END'))
        for r,s in zip(ends,SEEDS,strict=True):
            assert len(r)==3 and int(r[1])==s and valid_sha(r[2])
            history.append(r[2])
    assert len(find('POOL_UPDATE'))==seen*2
    stop=24 if n==PILOT else 4000
    first=[]
    initial=[]
    rates=[]
    for s in SEEDS:
        for key in (f'POOL_START {s} {REFERENCE} {MATERIAL} {TABLE}',f'FLAT_TABLE {s} {TABLE} {RATIO}',
                    f'POOL_PARENT {s} {START} 64000 1280020 11272323072 {LR}',f'POOL_TABLE {s} {BANK} 262144',
                    f'PPO_REDUCTION {s} loss rollout',f'LIGHT_START control {s} 64001 0.995 0.9 0.006 0.01',
                    f'SEARCH_START {tag} {s} 0.006 {n}',f'HISTORY_START {s} flatplain 28800 0'):
            assert lines.count(key)==1,key
        row,=[r.split() for r in find('TARGET_START') if r.startswith(f'TARGET_START control {s} ')]
        assert row[3]==BANK and valid_sha(row[4]) and 0.<=float(row[5])<=1.e-4 and row[6:]==['0','age_zero']
        initial.append(row[4])
        v,=[r.split()[2:] for r in find('GROW_FIRST') if r.startswith(f'GROW_FIRST {s} ')]
        assert len(v)==3 and all(valid_sha(h) for h in v)
        first.append(v)
        u=[r.split() for r in find('POOL_UPDATE') if r.startswith(f'POOL_UPDATE {s} ')]
        assert [int(r[2]) for r in u]==list(range(1,seen+1))
        assert [float(r[3]) for r in u]==[.006]*min(seen,stop)+[0.]*max(0,seen-stop)
        rates.append([float(r[4]) for r in u])
    for k in ('FLAT_TABLE','HISTORY_START','TARGET_START','GROW_FIRST','POOL_PARENT','POOL_START'):
        assert len(find(k))==2
    assert first[0][0]!=first[1][0] and initial[0]!=initial[1]
    assert rates[0]==rates[1] and [float(x) for _,x in audits]==[LR]+rates[0][:-1]
    assert np.isfinite(rates).all() and min(rates[0])>=9.9999997e-6 and max(rates[0])<=.010001
    if n==PILOT:
        assert pilot is None
    else:
        assert pilot['stem']==ident(64036)[0] and pilot['parent']==START and pilot['code']==TRAIN
        assert pilot['solver_faults']==0 and pilot['first']==first and pilot['initial']==initial
        assert pilot['table']==TABLE and pilot['ratio']==RATIO and pilot['updates']==PILOT
    summary=None
    if step>=100:
        total=np.sum(progress(lines,'control',seen)['FIVE_WINDOW'][:step//100],axis=0)
        assert total[:,1].sum()==counts[step-1,1] and total[:,0].sum()==ticks*8192
        summary=total.tolist()
    return dict(stem=tag,method=NAME,age=age,arm='control',bank=BANK,code=TRAIN,sim=SIM,parent=START,
                updates=step,entropy_on=min(step,stop),entropy_off=max(0,step-stop),seeds=list(SEEDS),
                first=first,initial=initial,actions=rollout(lines,SEEDS),history=history,
                ticks=ticks,verified_at=last,lr=rates[0][step-1],table=TABLE,ratio=RATIO,training=summary,
                solver_faults=0,observed=counts[step-1].tolist(),prefix=sha256(raw).hexdigest())

"""Audit single-table continuation from 54k or 58k, with the specified entropy bonus."""
import ast
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from five_banks import OFFICIAL
from grow_source import PARENTS
from grow_state import SIM,BANK,REFERENCE,MATERIAL,rollout,valid_sha
from light_report import progress
from pool_publish import TABLE,LR,INITIAL

TRAIN='d90ba345567031dedc43df2fc106cc327c770ae2'
BASE={'direct':54000,'reclose':58000}
MATCH='550574a1f71b6bc0e348e5ae7b9b70d141611c02'
MATCH_ENTROPY={'matchclose':0.,'matchopen':.006}
LAG='d4c88e544f6bfa5e68535b68bddc81df67ae8b61'
ALL_BASE={**BASE,**dict.fromkeys(MATCH_ENTROPY,58000),'lagclose':58000}


def spec(kind,n):
    assert n in (40,1000)
    base=ALL_BASE[kind]
    if kind=='direct':
        seed=66
        method='poolplain'
        origin=dict(actor=OFFICIAL,table=TABLE,lr=LR)
    elif kind=='reclose':
        seed=68
        method='growplain'
        origin=PARENTS[method]
    elif kind=='lagclose':
        seed=68
        method=kind
        if method in PARENTS:
            origin=PARENTS[method]
        else:
            from lag_build import PRIOR
            origin=dict(PARENTS['growplain'],**PRIOR)
        assert origin['job']=='SearchFlowplainS66U5000' and origin['table']=='3bb9d07decbae41729070744a2b6f03e4a7450b3f4e3dc61fd7efe1c46b019e4'
    else:
        from flat_source import TABLE as uniform,RATIO
        seed=68
        method=kind
        # The isolated training package renames growplain to disjoint output stems.
        donor=PARENTS['growplain' if 'growplain' in PARENTS else method]
        assert donor['job']=='SearchFlowplainS66U5000'
        assert donor['table']!=uniform and donor['ratio']!=RATIO
        origin=dict(donor,table=uniform,ratio=RATIO,donor_table=donor['table'],donor_ratio=donor['ratio'])
    return f'Search{method.capitalize()}S{seed}U{n}',method,(seed,seed+1),base,origin


def cut(raw,n):
    match,=re.finditer(rb'(?m)^VERIFIED [^ \r\n]+ '+str(n*32).encode()+rb' [0-9]+\n',raw)
    return raw[:match.end()]


def trace(raw,kind,n):
    tag,method,seeds,base,entry=spec(kind,n)
    assert cut(raw,n)==raw
    lines=raw.decode().splitlines()
    def rows(k):
        return [v for v in lines if v.startswith(k+' ')]
    assert not any('SOLVER_FAULT' in v or v.startswith(('Traceback','RuntimeError','AssertionError',
                   'FIVE_FAILURE ','GROW_SCORE ','FLOW_READY ','FLOW_FIT ','HISTORY_READY ',
                   'TEMPORAL ','LIGHT_TREE ','SPLIT_FINAL ','CAUSE_START ')) for v in lines)
    header,=rows('HOST_RUN')
    _,name,gpu,other,sim,code=header.split()
    entropy=MATCH_ENTROPY.get(kind,0.)
    commit=LAG if kind=='lagclose' else MATCH if kind in MATCH_ENTROPY else TRAIN
    assert name==tag and (sim,code)==(SIM,commit)
    assert int(gpu) in (0,2,4,6) and int(other)==int(gpu)+1
    assert rows('CAP')==['CAP 0.0']*2 and len(rows('FIVE_OFFICIAL'))==2
    assert all('success_reward' in s and 'weight=25.0' in s for s in rows('FIVE_OFFICIAL'))
    age=base+n
    ticks=n*32
    _,path,at,sealed=lines[-1].split()
    p=Path(path)
    assert int(at)==ticks and ticks<=int(sealed)<=ticks+352 and p.name==f'model_{age}.pt'
    assert p.parent.name.endswith('_five_4096_0') and p.parent.parents[3].name==tag
    assert p.parent.parts[-4:-1]==('logs','rsl_rl','nist')
    assert lines.count(f'STAGED {path} {ticks}')==1
    a,b=rows('CONTINUE')
    start=Path(a.split()[1])
    lr=entry['lr']
    assert start.name==f'model_{base}.pt'
    if base==58000:
        assert start.parent.parents[3].name==entry['job']
    assert a==b==f'CONTINUE {start} next {base+1} lr {lr} fresh reset statistics'
    updates=[v.split(' lr ') for v in rows('AUDIT')]
    assert [int(v.split()[1]) for v,_ in updates]==list(range(32,ticks+1,32))
    counts=np.asarray([ast.literal_eval(v.split(' ',2)[2]) for v,_ in updates])
    assert counts.shape==(n,5) and counts.dtype.kind in 'iu' and counts.min()>=0
    assert not counts[:,[0,4]].any() and (np.diff(counts,axis=0)>=0).all()
    assert rows('TRAIN_END')==[f'TRAIN_END {ticks} {counts[-1].tolist()}']
    rates=[]
    initial=[]
    first=[]
    assert len(rows('POOL_UPDATE'))==2*n
    for rank,seed in enumerate(seeds):
        for line in (f"POOL_START {seed} {REFERENCE} {MATERIAL} {entry['table']}",
                     f"POOL_PARENT {seed} {entry['actor']} {base} {(base+1)*20} {8388739072+(base-53000)*262144} {lr}",
                     f'POOL_TABLE {seed} {BANK} 262144',f'PPO_REDUCTION {seed} loss rollout',
                     f'LIGHT_START control {seed} {base+1} 0.995 0.9 {entropy} 0.01',f'SEARCH_START {tag} {seed} {entropy} {n}'):
            assert lines.count(line)==1,line
        one,=[v.split() for v in rows('TARGET_START') if v.startswith(f'TARGET_START control {seed} ')]
        assert one[3]==BANK and valid_sha(one[4]) and 0<=float(one[5])<=1.e-4 and one[6:]==['0','age_zero']
        initial.append(one[4])
        seq=[v.split() for v in rows('POOL_UPDATE') if v.startswith(f'POOL_UPDATE {seed} ')]
        assert [int(v[2]) for v in seq]==list(range(1,n+1)) and all(float(v[3])==entropy for v in seq)
        rates.append([float(v[4]) for v in seq])
        if base==58000:
            assert lines.count(f"GROW_TABLE {seed} {entry['risk']} {entry['table']} {entry['ratio']}")==1
            row,=[v.split()[2:] for v in rows('GROW_FIRST') if v.startswith(f'GROW_FIRST {seed} ')]
            assert len(row)==3 and all(valid_sha(s) for s in row)
            first.append(row)
            assert lines.count(f"FLOW_START {rank} {entry['model']}")==1
            assert lines.count(f"FLOW_END {rank} {entry['model']}")==1
    if base==58000:
        assert all(len(rows(k))==2 for k in ('GROW_FIRST','FLOW_START','FLOW_END','GROW_TABLE'))
    else:
        assert initial==list(INITIAL)
        assert not any(rows(k) for k in ('GROW_FIRST','FLOW_START','FLOW_END','GROW_TABLE'))
    assert rates[0]==rates[1] and [float(v) for _,v in updates]==[lr,*rates[0][:-1]]
    assert all(9.9999997e-6<=v<=.010001 for v in rates[0])
    summary=None
    if n==1000:
        total=np.sum(progress(lines,'control',n)['FIVE_WINDOW'],axis=0)
        assert total[:,1].sum()==counts[-1,1] and total[:,0].sum()==ticks*8192
        summary=total.tolist()
    return dict(stem=tag,code=code,method=method,kind=kind,age=age,updates=n,base=base,
                start=entry['actor'],entropy=entropy,seeds=list(seeds),initial=initial,first=first,
                actions=rollout(lines,seeds),table=entry['table'],initial_lr=lr,lr=rates[0][-1],
                solver_faults=0,training=summary,observed=counts[-1].tolist(),verified_at=int(sealed),
                prefix=sha256(raw).hexdigest())

"""Validate a sealed training prefix without reading policy evaluations or scores."""
from ast import literal_eval
from hashlib import sha256
from pathlib import Path
import re
import numpy as np

from catalog_pairs import FLAT,METHODS,RISK
from catalog_proof import DIVISOR,schedule
from pool_publish import OFFICIAL,BANK,REFERENCE,MATERIAL,INITIAL,LR,cut
from light_report import progress

TRAIN='b0d92b630fb97577dcdab8728ce957edbc705f9f'
SIM='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
AGES=tuple(range(55000,59001,1000))


def ident(name,age):
    assert name in METHODS and age in (54036,*AGES)
    n=36 if age==54036 else 5000
    return f'Search{name.capitalize()}S66U{n}',n,'tree' if DIVISOR[name] else 'control'


def history(lines,name,n,last):
    points=schedule(name,n)
    for seed in (66,67):
        first=' '.join(map(str,['HISTORY_START',seed,name,28800,DIVISOR[name],*points]))
        assert lines.count(first)==1
    assert sum(x.startswith('HISTORY_START ') for x in lines)==2
    events=[s.split() for s in lines if s.startswith('HISTORY_READY ')]
    due=[p for p in points if p<=last]
    assert len(events)==2*len(due)
    result=[]
    prev=[4096,4096]
    for tick in due:
        a,b=sorted(v for v in events if int(v[2])==tick)
        assert [a[1],b[1]]==['66','67'] and a[4:]==b[4:] and len(a)==6
        assert re.fullmatch('[0-9a-f]{64}',a[4]) and 0<=float(a[5])<=1.
        offset=[int(v[3]) for v in (a,b)]
        assert all(x>y for x,y in zip(offset,prev,strict=True))
        result.append(dict(tick=tick,table=a[4],tv=float(a[5]),offsets=offset))
        prev=offset
    ends=sorted(s.split() for s in lines if s.startswith('HISTORY_END '))
    if last==n*32:
        assert len(ends)==2 and [a[1] for a in ends]==['66','67']
        for i,r in enumerate(ends):
            assert re.fullmatch('[0-9a-f]{64}',r[2])
            assert list(map(int,r[3:]))==[a['offsets'][i] for a in result]
    else:
        assert not ends
    return result


def start(name,arm,lines,pilot):
    table=FLAT if name=='flatplain' else RISK
    assert pilot['stem']==ident(name,54036)[0] and pilot['updates']==36 and pilot['solver_faults']==0
    assert pilot['arm']==arm and pilot['start']==OFFICIAL and pilot['reference']['table']==table
    assert pilot['history']['method']==name and pilot['history']['denominator']==DIVISOR[name]
    assert len(pilot['ranks'])==2
    initial=[]
    for i,r in enumerate(pilot['ranks']):
        s=66+i
        assert r['seed']==s and r['material']==MATERIAL and r['error']==0.
        first=r['initial']
        assert re.fullmatch('[0-9a-f]{64}',first)
        assert (first==INITIAL[i])==(name!='flatplain')
        for key in [f'POOL_START {s} {REFERENCE} {MATERIAL} {table}',
                    f'TARGET_START {arm} {s} {BANK} {first} 0.0 0 age_zero',
                    f'POOL_PARENT {s} {OFFICIAL} 54000 1080020 8650883072 {LR}',
                    f'POOL_TABLE {s} {BANK} 262144',f'PPO_REDUCTION {s} loss rollout',
                    f'LIGHT_START {arm} {s} 54001 0.995 0.9 0.006 0.01']:
            assert lines.count(key)==1,key
        initial.append(first)
    return initial


def trace(raw,name,age,pilot):
    stem,n,arm=ident(name,age)
    step=age-54000
    ticks=step*32
    assert raw==cut(raw,age)
    lines=raw.decode().splitlines()
    assert not any('SOLVER_FAULT' in s or s.startswith(('Traceback','RuntimeError','FIVE_FAILURE ')) for s in lines)
    def find(k):
        return [s for s in lines if s.startswith(k+' ')]
    header,=find('HOST_RUN')
    _,tag,g,h,sim,code=header.split()
    assert tag==stem and (sim,code)==(SIM,TRAIN) and int(g) in (0,2,4,6) and int(h)==int(g)+1
    assert find('CAP')==['CAP 0.0']*2 and len(find('FIVE_OFFICIAL'))==2
    assert all('success_reward' in s and 'weight=25.0' in s for s in find('FIVE_OFFICIAL'))
    a,b=find('CONTINUE')
    assert a==b and a.split()[2:6]==['next','54001','lr',str(LR)]
    assert a.split()[1].endswith('/model_54000.pt')
    _,path,cutoff,sealed=lines[-1].split()
    p=Path(path)
    assert lines[-1].startswith('VERIFIED ') and int(cutoff)==ticks
    assert p.name==f'model_{age}.pt' and p.parent.name.endswith('_five_4096_0')
    assert p.parent.parents[3].name==stem and p.parent.parts[-4:-1]==('logs','rsl_rl','nist')
    assert lines.count(f'STAGED {path} {ticks}')==1
    sealed=int(sealed)
    assert ticks<=sealed<=ticks+352
    seen=sealed//32-1 if step<n else n
    if step<n:
        assert step<=seen<n and sealed%32==0 and not find('TRAIN_END')
    audits=[s.split(' lr ') for s in find('AUDIT')]
    assert [int(s.split()[1]) for s,_ in audits]==list(range(32,seen*32+1,32))
    counts=np.asarray([literal_eval(s.split(' ',2)[2]) for s,_ in audits])
    assert counts.shape==(seen,5) and counts.dtype.kind in 'iu' and counts.min()>=0
    assert not counts[:,[0,4]].any() and (np.diff(counts,axis=0)>=0).all()
    if step==n:
        assert find('TRAIN_END')==[f'TRAIN_END {ticks} {counts[-1].tolist()}']
    initial=start(name,arm,lines,pilot)
    change=24 if n==36 else 4000
    assert len(find('POOL_UPDATE'))==2*seen
    rates=[]
    for seed in (66,67):
        assert lines.count(f'SEARCH_START {stem} {seed} 0.006 {n}')==1
        vals=[s.split() for s in find('POOL_UPDATE') if s.startswith(f'POOL_UPDATE {seed} ')]
        assert [int(v[2]) for v in vals]==list(range(1,seen+1))
        assert [float(v[3]) for v in vals]==[.006]*min(seen,change)+[0.]*max(0,seen-change)
        rates.append([float(v[4]) for v in vals])
    assert rates[0]==rates[1] and [float(v) for _,v in audits]==[LR]+rates[0][:-1]
    assert min(rates[0])>=9.9999997e-6 and max(rates[0])<=.010001
    assert not find('FLOW_READY') and not find('FLOW_START')
    updates=history(lines,name,n,seen*32)
    windows=progress(lines,'control',seen)['FIVE_WINDOW']
    summary=None
    if step>=100:
        totals=np.sum(windows[:step//100],axis=0)
        assert totals[:,1].sum()==counts[step-1,1] and totals[:,0].sum()==ticks*8192
        summary=totals.tolist()
    return dict(stem=stem,age=age,method=name,arm=arm,parent=OFFICIAL,bank=BANK,code=TRAIN,sim=SIM,
                initial=initial,history=updates,divisor=DIVISOR[name],entropy_on=min(change,step),
                entropy_off=max(step-change,0),ticks=ticks,verified_at=sealed,lr=rates[0][step-1],
                training=summary,solver_faults=0,log=sha256(raw).hexdigest())

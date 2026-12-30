"""Read the four-rollout prefix. A PPO update is 128 simulator ticks and 32 selected rows per lane."""
from ast import literal_eval
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

from more_plan import PARENTS as ORIGINAL,REFERENCE

AGES=(85000,86000)
UPDATES=2000
PILOT=36
METHODS={'wpick':'focus'}
PARENTS={k:ORIGINAL['growplain'] for k in METHODS}

TRAIN='c55bdbd4bf7082b39a08d4097ad66e830f52e1bb'
SIM='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
MATERIAL='aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'
SEEDS=(80,81)


def ident(name,age):
    assert name in PARENTS
    assert age in AGES or age==84000+PILOT
    n=PILOT if age==84000+PILOT else UPDATES
    return f'{name.capitalize()}GrowplainS80U{n}',n,'control'


def cut(raw,age):
    assert age in AGES or age==84000+PILOT
    t=(age-84000)*128
    all_matches=list(re.finditer(rb'(?m)^VERIFIED [^ \r\n]+ '+str(t).encode()+rb' [0-9]+\n',raw))
    assert len(all_matches)==1, (age,len(all_matches))
    match,=all_matches
    return raw[:match.end()]


def verified(log,age):
    path=Path(cut(log.read_bytes(),age).splitlines()[-1].split()[1].decode())
    assert path.name==f'model_{age}.pt'
    return path


def valid_sha(x):
    return re.fullmatch('[0-9a-f]{64}',x) is not None


def rollout(lines,seeds):
    """Fingerprints only. The simulator may also consume randomness between calls."""
    seq=[v.split() for v in lines if v.startswith('GROW_ACTION ')]
    end=[v.split() for v in lines if v.startswith('GROW_BEFORE_UPDATE ')]
    assert len(seq)==len(seeds)*32 and len(end)==len(seeds)
    out=[]
    for s in seeds:
        part=[v for v in seq if int(v[1])==s]
        assert [int(v[2]) for v in part]==list(range(32))
        assert all(len(v)==6 and all(valid_sha(t) for t in v[3:]) and v[3]!=v[4] for v in part)
        stop,=[v for v in end if int(v[1])==s]
        assert len(stop)==3 and valid_sha(stop[2])
        # Interleaving of the two processes is arbitrary. Only their local order matters.
        key=(f'GROW_ACTION {s} ',f'GROW_BEFORE_UPDATE {s} ',f'POOL_UPDATE {s} 1 ')
        order=[v.split()[0] for v in lines if v.startswith(key)]
        assert order==['GROW_ACTION']*32+['GROW_BEFORE_UPDATE','POOL_UPDATE']
        out.append(dict(seed=s,before=[v[3] for v in part],after=[v[4] for v in part],
                        actions=[v[5] for v in part],update=stop[2]))
    return out


def stream_match(a,b,check_end=True):
    """Physical observations can differ after t=0. Audit every available RNG bracket."""
    assert len(a)==len(b)==len(SEEDS)
    differences=[]
    for s,x,y in zip(SEEDS,a,b,strict=True):
        assert x['seed']==y['seed']==s
        for k in ('before','after'):
            assert len(x[k])==32 and x[k]==y[k],(s,k)
        if check_end:
            assert x['update']==y['update'],(s,'update')
        assert len(x['actions'])==len(y['actions'])==32
        d=[i for i,(p,q) in enumerate(zip(x['actions'],y['actions'],strict=True)) if p!=q]
        assert 0 not in d,(s,'first action')
        differences.append(dict(seed=s,changed=len(d),first=d[0] if d else None))
    return differences


def refits(lines,entry,n,seen):
    times=[2048,4608] if n==PILOT else [256000]
    due=[t for t in times if t<=seen*128]
    def rows(k):
        return [s.split() for s in lines if s.startswith(k+' ')]
    assert sorted(rows('FLOW_START'))==[['FLOW_START',str(i),entry['model'],*map(str,times)] for i in range(2)]
    records=rows('FLOW_READY')
    assert len(records)==2*len(due)
    changes=[]
    previous=[4096,4096]
    for t in due:
        a,b=sorted(r for r in records if int(r[2])==t)
        assert [a[1],b[1]]==['0','1'] and a[3:5]==b[3:5] and a[6:]==b[6:] and len(a)==len(b)==7
        assert all(valid_sha(v) for v in a[3:5]) and 0<=float(a[-1])<=1
        offsets=[int(a[5]),int(b[5])]
        assert all(x>y for x,y in zip(offsets,previous,strict=True))
        assert a[3] not in [entry['model'],*[v['network'] for v in changes]]
        changes.append(dict(at=t,network=a[3],sha=a[4],offsets=offsets,tv=float(a[-1])))
        previous=offsets
    if seen==n:
        assert len(changes)==len(times)
        assert sorted(rows('FLOW_END'))==[['FLOW_END',str(i),changes[-1]['network'],
                                            *[str(v['offsets'][i]) for v in changes]] for i in range(2)]
    else:
        assert not rows('FLOW_END')
    assert not rows('GROW_SCORE')
    return changes


def trace(raw,name,age,pilot=None):
    tag,n,arm=ident(name,age)
    entry=PARENTS[name]
    assert raw==cut(raw,age)
    lines=raw.decode().splitlines()
    assert not any('SOLVER_FAULT' in s or s.startswith(('Traceback','RuntimeError','FIVE_FAILURE ')) for s in lines)
    def rows(key):
        return [s for s in lines if s.startswith(key+' ')]
    assert sorted(rows('PACKET_STREAM_OK'))==[f'PACKET_STREAM_OK {s} 32' for s in SEEDS]
    assert not rows('PACKET_STREAM_MISMATCH')
    header,=rows('HOST_RUN')
    _,stem,g,h,sim,code=header.split()
    assert stem==tag and (sim,code)==(SIM,TRAIN) and int(g) in (0,2,4,6) and int(h)==int(g)+1
    assert rows('CAP')==['CAP 0.0']*2 and len(rows('FIVE_OFFICIAL'))==2
    assert all('success_reward' in s and 'weight=25.0' in s for s in rows('FIVE_OFFICIAL'))
    a,b=rows('CONTINUE')
    lr=entry['lr']
    assert a==b and a.split()[2:]==['next','84001','lr',str(lr),'fresh','reset','statistics']
    source=Path(a.split()[1])
    assert source.name=='model_84000.pt' and source.parent.parents[3].name==entry['job']
    step=age-84000
    ticks=step*128
    verdict,path,limit,sealed=lines[-1].split()
    p=Path(path)
    assert verdict=='VERIFIED' and int(limit)==ticks and p.name==f'model_{age}.pt'
    assert p.parent.name.endswith('_five_4096_0') and p.parent.parents[3].name==tag
    assert p.parent.parts[-4:-1]==('logs','rsl_rl','nist')
    assert lines.count(f'STAGED {path} {ticks}')==1
    sealed=int(sealed)
    assert ticks<=sealed<=ticks+(350 if step==n else 384)
    seen=sealed//128-1 if step<n else n
    if step<n:
        assert step<=seen<n and sealed%128==0 and not rows('TRAIN_END')
    audits=[x.split(' lr ') for x in rows('AUDIT')]
    assert [int(x.split()[1]) for x,_ in audits]==list(range(128,seen*128+1,128))
    count=np.asarray([literal_eval(x.split(' ',2)[2]) for x,_ in audits])
    assert count.shape==(seen,5) and count.dtype.kind in 'iu' and count.min()>=0
    assert not count[:,[0,4]].any() and (np.diff(count,axis=0)>=0).all()
    if step==n:
        assert rows('TRAIN_END')==[f'TRAIN_END {ticks} {count[-1].tolist()}']
    assert len(rows('POOL_UPDATE'))==2*seen
    cutover=n
    if step==n:
        assert sorted(rows('GROUP_TRAIN_END'))==[f'GROUP_TRAIN_END {j} {n} {ticks} {METHODS[name]}' for j in (0,1)]
    first=[]
    rates=[]
    initial=[]
    for s in SEEDS:
        for key in (f"POOL_START {s} {REFERENCE} {MATERIAL} {entry['table']}",
                    f"POOL_PARENT {s} {entry['actor']} 84000 1680020 16515203072 {lr}",
                    f"GROW_TABLE {s} {entry['risk']} {entry['table']} {entry['ratio']}",
                    f'POOL_TABLE {s} {BANK} 262144',f'PPO_REDUCTION {s} loss rollout',
                    f'LIGHT_START {arm} {s} 84001 0.995 0.9 0.006 0.01',f'SEARCH_START {tag} {s} 0.006 {n}'):
            assert lines.count(key)==1,key
        one,=[r.split() for r in rows('TARGET_START') if r.startswith(f'TARGET_START {arm} {s} ')]
        assert one[3]==BANK and valid_sha(one[4]) and 0<=float(one[5])<=1.e-4 and one[6:]==['0','age_zero']
        initial.append(one[4])
        row,=[r.split()[2:] for r in rows('GROW_FIRST') if r.startswith(f'GROW_FIRST {s} ')]
        assert len(row)==3 and all(valid_sha(v) for v in row)
        first.append(row)
        vals=[r.split() for r in rows('POOL_UPDATE') if r.startswith(f'POOL_UPDATE {s} ')]
        assert [int(r[2]) for r in vals]==list(range(1,seen+1))
        assert [float(r[3]) for r in vals]==[.006]*min(seen,cutover)+[0.]*max(0,seen-cutover)
        rates.append([float(r[4]) for r in vals])
    assert not any(rows(k) for k in ('CAUSE_START','LIGHT_TREE','TEMPORAL','SPLIT_FINAL'))
    assert first[0][0]!=first[1][0] and len(rows('GROW_FIRST'))==len(rows('GROW_TABLE'))==2
    if n==PILOT:
        assert pilot is None
    else:
        assert pilot['stem']==ident(name,84000+PILOT)[0] and pilot['updates']==PILOT
        assert pilot['start']==entry['actor'] and pilot['solver_faults']==0 and pilot['first']==first
        assert pilot['reference']['table']==entry['table'] and pilot['reference']['sha']==REFERENCE
        assert pilot['initial']==initial and pilot['arm']==arm and pilot['code']==TRAIN
        stream_match(pilot['actions'],rollout(lines,SEEDS))
        assert pilot['method']==name
    assert rates[0]==rates[1] and [float(v) for _,v in audits]==[lr]+rates[0][:-1]
    assert min(rates[0])>=9.9999997e-6 and max(rates[0])<=.010001 and np.isfinite(rates).all()
    changes=refits(lines,entry,n,seen)
    summary=None
    if step>=100:
        def wins(key,n):
            a=[r.split(' ',2) for r in rows(key)]
            assert [int(t) for _,t,_ in a]==list(range(3200,32*n+1,3200))
            return [literal_eval(w) for _,_,w in a]
        all_steps=wins('FIVE_WINDOW',4*seen)
        for frame,risk in zip(all_steps,wins('RISK_WINDOW',4*seen),strict=True):
            v=np.asarray(frame)
            assert v.shape==(5,5) and v.min()>=0 and v[:,0].sum()==3200*8192
            a,b,c,s,f=v.T
            assert ((c<=f)&(f<=c+s)&(c+s<=b)).all()
            assert np.array_equal(np.stack((a,b,b-c),1),[[r['steps'],r['done'],r['failed']] for r in risk])
        for roll,draw in zip(wins('RISK_TRACE',seen),wins('RISK_DRAWS',seen),strict=True):
            c=np.asarray(roll)
            d=np.asarray(draw)
            assert c.shape==(100,4) and (c==c[:,:1]*[1,5,1,1]).all()
            assert d.shape==(5,2) and d[:,0].sum()==100*32*8192*5 and d[:,1].sum()==5*c[:,0].sum()
        total=np.sum(all_steps[:step//25],axis=0)
        assert total[:,1].sum()==count[step-1,1] and total[:,0].sum()==ticks*8192
        summary=total.tolist()
    return dict(stem=tag,age=age,method=name,arm=arm,parent=entry['actor'],bank=BANK,code=TRAIN,
                sim=SIM,initial=initial,first=first,actions=rollout(lines,SEEDS),changes=changes,
                entropy_on=min(step,cutover),
                entropy_off=max(0,step-cutover),ticks=ticks,verified_at=sealed,lr=rates[0][step-1],
                training=summary,solver_faults=0,log=sha256(raw).hexdigest())

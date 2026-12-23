"""Accept a completed, sealed 64k restart only with its recorded reset law and no interim refits."""
from ast import literal_eval
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from cool_state import cut
from finish_lock import spec,expand,source,SEEDS,PILOT,STEPS,BASE
from grow_state import SIM,BANK,REFERENCE,MATERIAL,valid_sha,rollout
from light_report import progress
from light_split import banner
from temporal_rank import metadata

TRAIN='04b39449925eb8f06f857f711e446b027dc271d7'


def doc():
    path=Path('finishParents65.json')
    if not path.exists():
        path=Path(__file__).with_name(path.name)
    content=path.read_bytes()
    return expand(json.loads(content)),sha256(content).hexdigest()


def trace(raw,name,n,entries=None):
    tag,arm=spec(name,n)
    if entries is None:
        entries=doc()[0]
    parent=entries[name]
    assert parent['mode']==arm and parent['source']==source(name)
    assert raw==cut(raw,n)
    lines=raw.decode().splitlines()
    def rows(key):
        return [v for v in lines if v.startswith(key+' ')]
    def once(line):
        assert lines.count(line)==1,line
    forbidden=('Traceback','RuntimeError','AssertionError','FIVE_FAILURE ','FLOW_FIT ','FLOW_READY ',
               'FLOW_PATHS ','HISTORY_READY ','CUDA error')
    assert not any('SOLVER_FAULT' in v or v.startswith(forbidden) for v in lines)
    header,=rows('HOST_RUN')
    _,stem,g,h,sim,code=header.split()
    assert (stem,sim,code)==(tag,SIM,TRAIN) and int(g) in (0,2,4,6) and int(h)==int(g)+1
    assert rows('CAP')==['CAP 0.0']*2 and len(rows('FIVE_OFFICIAL'))==2
    assert all('success_reward' in s and 'weight=25.0' in s for s in rows('FIVE_OFFICIAL'))
    a,b=rows('CONTINUE')
    start=Path(a.split()[1])
    lr=parent['lr']
    assert start.name=='model_64000.pt' and start.parent.parents[3].name==parent['job']
    assert a==b==f'CONTINUE {start} next 64001 lr {lr} fresh reset statistics'
    ticks=n*32
    verb,path,last,sealed=lines[-1].split()
    out=Path(path)
    assert verb=='VERIFIED' and int(last)==ticks and ticks<=int(sealed)<=ticks+352
    assert out.name==f'model_{BASE+n}.pt' and out.parent.parts[-4:-1]==('logs','rsl_rl','nist')
    assert out.parent.name.endswith('_five_4096_0') and out.parent.parents[3].name==tag
    once(f'STAGED {path} {ticks}')
    audits=[v.split(' lr ') for v in rows('AUDIT')]
    assert [int(v.split()[1]) for v,_ in audits]==list(range(32,ticks+1,32))
    count=np.asarray([literal_eval(v.split(' ',2)[2]) for v,_ in audits])
    assert count.shape==(n,5) and count.dtype.kind in 'iu' and count.min()>=0
    assert not count[:,[0,4]].any() and (np.diff(count,axis=0)>=0).all()
    assert rows('TRAIN_END')==[f'TRAIN_END {ticks} {count[-1].tolist()}']
    pair=('POOL_START','POOL_PARENT','POOL_TABLE','PPO_REDUCTION','LIGHT_START','SEARCH_START',
          'GROW_TABLE','GROW_FIRST','FLOW_START','FLOW_END','TARGET_START')
    assert all(len(rows(k))==2 for k in pair)
    split=('CAUSE_START','LIGHT_TREE','TEMPORAL','GROW_SCORE')
    assert all(len(rows(k))==(2 if arm=='tree' else 0) for k in split)
    assert len(rows('POOL_UPDATE'))==2*n
    assert len(rows('SPLIT_FINAL'))==len(rows('JOINT_COUNTS'))==int(arm=='tree')
    initial=[]
    first=[]
    scores=[]
    rates=[]
    for rank,seed in enumerate(SEEDS):
        for expected in (f"POOL_START {seed} {REFERENCE} {MATERIAL} {parent['table']}",
                         f"POOL_PARENT {seed} {parent['actor']} 64000 1280020 11272323072 {lr}",
                         f"POOL_TABLE {seed} {BANK} 262144",f'PPO_REDUCTION {seed} loss rollout',
                         f'LIGHT_START {arm} {seed} 64001 0.995 0.9 0.0 0.01',f'SEARCH_START {tag} {seed} 0.0 {n}',
                         f"GROW_TABLE {seed} {parent['risk']} {parent['table']} {parent['ratio']}",
                         f"FLOW_START {rank} {parent['model']}",f"FLOW_END {rank} {parent['model']}"):
            once(expected)
        sample=[v.split() for v in rows('TARGET_START') if v.startswith(f'TARGET_START {arm} {seed} ')]
        assert len(sample)==1
        init=sample[0]
        assert init[3]==BANK and valid_sha(init[4]) and 0<=float(init[5])<=1.e-4 and init[6:]==['0','age_zero']
        initial.append(init[4])
        batch=[s.split()[2:] for s in rows('GROW_FIRST') if s.startswith(f'GROW_FIRST {seed} ')]
        assert len(batch)==1
        v=batch[0]
        assert len(v)==3 and all(valid_sha(x) for x in v)
        first.append(v)
        if arm=='tree':
            timing=metadata('softtime')
            once(f"CAUSE_START {seed} {parent['risk']} safety")
            once(f"LIGHT_TREE {seed} {banner(8,50)} {820000+seed}")
            once(f"TEMPORAL {seed} softtime {timing['model']} {timing['calibration']}")
            line,=[v for v in rows('GROW_SCORE') if v.startswith(f'GROW_SCORE {rank} ')]
            token=line.split()
            assert len(token)==5 and token[2:4]==['8',parent['model']] and valid_sha(token[-1])
            stream=[s for s in lines if s==line or s.startswith(f'GROW_ACTION {seed} ')]
            assert stream.index(line)==8
            scores.append(token[-1])
        seq=[s.split() for s in rows('POOL_UPDATE') if s.startswith(f'POOL_UPDATE {seed} ')]
        assert [int(v[2]) for v in seq]==list(range(1,n+1)) and all(float(v[3])==0. for v in seq)
        rates.append([float(v[4]) for v in seq])
    assert first[0][0]!=first[1][0]
    assert rates[0]==rates[1] and [float(v) for _,v in audits]==[lr,*rates[0][:-1]]
    assert all(9.9999997e-6<=v<=.010001 for v in rates[0])
    summary=None
    if n==STEPS:
        total=np.sum(progress(lines,'control',n)['FIVE_WINDOW'],axis=0)
        assert total[:,1].sum()==count[-1,1] and total[:,0].sum()==ticks*8192
        summary=total.tolist()
    return dict(stem=tag,method=name,arm=arm,code=code,age=BASE+n,updates=n,base=BASE,bank=BANK,
                start=parent['actor'],source=parent['source'],entropy=0.,seeds=list(SEEDS),initial=initial,first=first,
                actions=rollout(lines,SEEDS),first_score=scores,table=parent['table'],ratio=parent['ratio'],
                risk=parent['risk'],classifier=parent['model'],initial_lr=lr,lr=rates[0][-1],
                solver_faults=0,training=summary,observed=count[-1].tolist(),verified_at=int(sealed),
                prefix=sha256(raw).hexdigest())


def agree(smoke,formal):
    assert smoke['updates']==PILOT and formal['updates']==STEPS
    for k in ('stem','code','method','arm','base','bank','start','source','entropy','seeds','initial','first',
              'table','ratio','risk','classifier','initial_lr'):
        if k=='stem':
            assert smoke[k].endswith('U40') and formal[k]==smoke[k][:-2]+'1000'
        else:
            assert smoke[k]==formal[k],k
    for a,b in zip(smoke['actions'],formal['actions'],strict=True):
        assert (a['before'][0],a['after'][0],a['actions'][0])==(b['before'][0],b['after'][0],b['actions'][0])

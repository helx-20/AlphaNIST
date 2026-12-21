"""Freeze one selection before new evaluation and verify four disjoint state tables."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from five import TASKS
from joint_compare import verified
from search_trial import Trial,START,SAFETY
from search_training import run as training, pair
from search_scoring import SCREEN,audit,confirmation
from search_screen import select
from state_risk import check_disjoint,digest,load


def plan(screen,curve,round_id=1):
    """Use only the registered endpoints. Never substitute an earlier peak."""
    assert round_id==1 and screen['selection_only'] and screen['updates']==1000
    assert screen['evaluation']['bank']==curve['bank']==SCREEN
    m=screen['evaluation']['models']
    net={k:m[k]['success']-m['ordinary']['success'] for k in ('split','mean')}
    assert net==screen['net'] and select(net)==screen['nomination']
    n=len(curve['compared'])
    assert n>=6 and n%2==0 and curve['decision']['points']==n
    long_net=curve['models'][f'tree{n}']['success']-curve['models'][f'control{n}']['success']
    if screen['nomination'] is not None:
        method=screen['nomination']
        updates=1000
    elif long_net>0 and curve['decision']['status']!='rising':
        assert n==6, 'a segmented run requires its own exact continuation design'
        method='repeat'
        updates=6000
    else:
        return None
    t=Trial(method,70,updates)
    return dict(wave=round_id,method=method,control=t.control.name,updates=updates,
                entropy=t.entropy,start=START,classifier=SAFETY,
                first_seeds=[70,72],evaluation_seeds=[2451000+i*100 for i in range(4)],
                short_gains=net,long_gain=long_net,long_points=n)


def freeze(root,screen_file,curve_file):
    choices=plan(json.loads(screen_file.read_text()),json.loads(curve_file.read_text()))
    if choices is None:
        raise ValueError('Neither screen qualifies for replication')
    choices.update(screen=digest(screen_file),curve=digest(curve_file))
    save_plan(root,choices,screen_file,curve_file)


def validate_records(screen,curve):
    """Do this before creating the lock, even when no extension will follow."""
    assert screen['evaluation']['bank']==curve['bank']==SCREEN
    n=len(curve['compared'])
    assert n>=6 and n%2==0 and n==curve['decision']['points']
    long=curve['models']
    short=screen['evaluation']['models']
    assert set(long)=={'start',*(f'{a}{i}' for i in range(1,n+1) for a in ('control','tree'))}
    assert set(short)=={'start','ordinary_default','ordinary',*screen['net']}
    for row in [*long.values(),*short.values()]:
        stamp=row.get('record')
        assert isinstance(stamp,str) and len(stamp)==64 and set(stamp)<=set('0123456789abcdef')
    for a,b in [('start','start'),('ordinary_default','control1')]:
        assert short[a]['record']==long[b]['record']
        assert short[a]['success']==long[b]['success']


def save_plan(root,choices,screen_file,curve_file,*,first_file=None):
    data={'curve':curve_file.read_bytes(),'screen':screen_file.read_bytes()}
    curve=json.loads(data['curve'])
    validate_records(json.loads(data['screen']),curve)
    assert (first_file is not None)==(choices['wave']==2)
    if first_file is not None:
        data['original_screen']=first_file.read_bytes()
        validate_records(json.loads(data['original_screen']),curve)
    lock=root/'search45'/f"wave{choices['wave']}"
    lock.mkdir(mode=0o700,parents=True,exist_ok=False)
    for k,payload in data.items():
        copy=lock/(k+'.json')
        with copy.open('xb') as f:
            f.write(payload)
        assert digest(copy)==choices[k]
    with (lock/'choice.json').open('x') as out:
        print(json.dumps(choices,allow_nan=False,indent=2),file=out)
    print('SEARCH_FROZEN',choices['method'],choices['updates'],digest(lock/'choice.json'))


def locked(root,stamp,wave=1):
    assert wave in (1,2)
    folder=root/'search45'/f'wave{wave}'
    lock=folder/'choice.json'
    assert len(stamp)==64 and digest(lock)==stamp
    p=json.loads(lock.read_text())
    assert p['start']==START and p['wave']==wave
    for k in ('screen','curve'):
        assert p[k]==digest(folder/(k+'.json'))
    if wave==1:
        assert p['classifier']==SAFETY and p['method'] in ('split','mean','repeat')
        assert p['first_seeds']==[70,72]
    else:
        assert p['original_screen']==digest(folder/'original_screen.json')
        assert p['classifier'] is None and p['first_seeds']==[74,76]
        assert p['method']=='history' and p['updates']==1000 and p['net']>0
        assert p['control']=='ordinary' and p['entropy']==0.
    assert p['evaluation_seeds']==[2450000+wave*1000+i*100 for i in range(4)]
    trials={}
    for i,s in enumerate(p['first_seeds'],1):
        t=Trial(p['method'],s,p['updates'])
        assert t!=t.control and p['entropy']==t.entropy and p['control']==t.control.name
        trials['c'+str(i)]=t.control
        trials['m'+str(i)]=t
    return folder,p,trials


def keys(bank):
    cells,state=bank['cells'],bank['state']
    assert cells.shape==(8192,) and state.shape==(8192,72) and state.dtype==torch.float32
    assert torch.isfinite(state).all() and ((cells>=0)&(cells<35)).all()
    return {(int(cell)%5,x.tobytes()) for cell,x in zip(cells.tolist(),(state+0.).numpy(),strict=True)}


def references(root,trials):
    """Includes the risk model's train, validation and diagnostic state tables."""
    a=root/'rollouts'
    prefix=a/'StableScale20'
    summary=load(prefix.with_suffix('.pt'))['summary']
    assert summary['sha']==START and digest(a/'StableEqual20.pt')==SAFETY
    assert load(a/'StableEqual20.pt')['summary']['banks']==summary['banks']
    paths=[a/('StableScale20-'+k)/'bank.pt' for k in ('train','valid','diag')]
    paths.extend(a/name/'bank.pt' for name in summary['extra_train'])
    assert [digest(path) for path in paths]==summary['banks']
    paths.extend([root/'eval7341/five7341.pt',root/'validation8741/bank.pt'])
    target=root/'target20'
    paths.extend(target/'runA'/f'catalog-{s}.pt' for s in (66,67))
    # Also exclude earlier pilot, partially captured and engineering tables when present.
    pilots=[f'{k}-{mode}' for k in ('H45000','J47000','K48000') for mode in ('train','valid','diag')]
    old=[root/'reset45000/bank.pt',*[a/x/'bank.pt' for x in pilots+['StableX10-train','smokePlainC']]]
    smoke=Trial('ordinary',970,36)
    old.extend(smoke.folder(target)/f'catalog-{s}.pt' for s in smoke.seeds)
    paths.extend(x for x in old if x.is_file())
    paths.extend(target/'checkA'/f'catalog-{s}.pt' for s in (966,967))
    fresh=target/'valueReplay/live-968/catalog-968.pt'
    if fresh.is_file():
        paths.append(fresh)
    if trials['m1'].name=='history':
        prior=root/'search45/wave1'
        if prior.is_dir():
            _,p,ts=locked(root,digest(prior/'choice.json'))
            paths.extend(prior/str(s)/'bank.pt' for s in p['evaluation_seeds'])
            for t in (ts['c1'],ts['c2']):
                paths.extend(t.folder(target)/f'catalog-{s}.pt' for s in t.seeds)
    return paths


def distinct(info,refs,catalogs,tables):
    """Each new training catalog and evaluation table must also be fresh relative to history."""
    forbidden=set()
    def insert(path,fresh):
        data=load(path)
        assert data['info']==info
        current=keys(data)
        if fresh:
            assert len(current)==8192 and not (forbidden&current)
        forbidden.update(current)
    for path in refs:
        insert(path,False)
    old=len(forbidden)
    for path in catalogs:
        insert(path,True)
    size=len(forbidden)
    for path in tables:
        insert(path,True)
    return dict(reference_tables=[digest(path) for path in refs],distinct_reference_states=old,
                training_tables=[digest(path) for path in catalogs],new_training_states=size-old,
                independent_tables=len(tables),new_states=len(forbidden)-size)


def disjoint(root,trials,folders):
    refs=references(root,trials)
    info=load(root/'validation8741/bank.pt')['info']
    catalogs=[t.folder(root/'target20')/f'catalog-{s}.pt' for t in (trials['c1'],trials['c2'])
              for s in t.seeds]
    assert len(catalogs)==len(set(catalogs))==4
    return distinct(info,refs,catalogs,[f/'bank.pt' for f in folders])


def trained(root,trials):
    target=root/'target20'
    start=Path(Path('stable.path').read_text().strip())
    assert digest(start)==START
    out={'start':('start',start)}
    reports={}
    banks=[]
    for label,t in trials.items():
        model=verified(Path(t.stem+'.log'),53000+t.updates)
        report=training(target,t)
        assert report['model']['sha']==digest(model)
        if t==t.control:
            for seed in t.seeds:
                b=load(t.folder(target)/f'catalog-{seed}.pt')
                for other in banks:
                    check_disjoint(b,other)
                banks.append(b)
        reports[label]=report
        out[label]=(label,model)
    for i in ('1','2'):
        pair(reports['c'+i],reports['m'+i])
    assert len({digest(path) for _,path in out.values()})==5
    return out,reports


def run(root,stamp,wave=1):
    folder,p,trials=locked(root,stamp,wave)
    records=[]
    samples=[]
    slots=[]
    models,details=trained(root,trials)
    checks=disjoint(root,trials,[folder/str(s) for s in p['evaluation_seeds']])
    for s in p['evaluation_seeds']:
        for label in models:
            lines=Path(f"test45-{s}-{label}.log").read_text().splitlines()
            assert f'TEST_VERIFIED {s} {label} {stamp}' in lines
            assert sum(row.startswith('EVAL_DONE 2560 ') for row in lines)==8
        sample,y,key=audit(folder/str(s),s,models)
        records.append(sample)
        samples.append(y)
        slots.append(key)
    matrix={k:np.stack([r[k] for r in samples]) for k in models}
    result=confirmation(matrix,np.stack(slots))
    return dict(tasks=list(TASKS),lock=stamp,plan=p,disjoint=checks,training=details,
                evaluations=records,result=result)


def check_prefix(original,final):
    """A later extension must retain every earlier policy and paired validation record."""
    assert original['bank']==final['bank']==SCREEN
    n,m=len(original['compared']),len(final['compared'])
    assert n==original['decision']['points'] and m==final['decision']['points']
    assert n>=6 and m>=n and n%2==m%2==0
    if n==m:
        assert original==final
        return
    assert original['decision']['status']=='rising'
    for name in ['start',*[f'{a}{i}' for i in range(1,n+1) for a in ('control','tree')]]:
        left,right=original['models'][name],final['models'][name]
        assert left['telemetry']['sha']==right['telemetry']['sha']
        assert len(left['record'])==64 and left['record']==right['record']
        for k in ('success','by_task','key','safety','timeout','steps'):
            assert left[k]==right[k]


def history_plan(history,screen,curve,prior,original=None):
    """An ordinary shared control is permitted in screening only."""
    assert history['selection_only'] and history['updates']==1000
    assert history['evaluation']['bank']==SCREEN and curve['decision']['status']!='rising'
    if original is not None:
        assert prior is not None
        check_prefix(original,curve)
    first=plan(screen,original if original is not None else curve)
    if first is not None:
        assert prior is not None and all(prior['plan'][k]==v for k,v in first.items())
        assert prior['result']['passed'] is False
    else:
        assert prior is None
    m=history['evaluation']['models']
    for k in ('ordinary','ordinary_default','start'):
        assert m[k]==screen['evaluation']['models'][k]
    net=m['history']['success']-m['ordinary']['success']
    assert history['net']=={'history':net}
    assert history['nomination']==('history' if net>0 else None)
    if net<=0:
        return None
    return dict(wave=2,method='history',control='ordinary',updates=1000,entropy=0.,
                start=START,classifier=None,first_seeds=[74,76],net=net,
                evaluation_seeds=[2452000+i*100 for i in range(4)])


def freeze_history(root,history_file,screen_file,curve_file):
    previous=root/'search45/wave1/choice.json'
    # Recompute any previous confirmation and log its digest before opening more data.
    prior=run(root,digest(previous)) if previous.is_file() else None
    hist,first,curve=[json.loads(p.read_text()) for p in (history_file,screen_file,curve_file)]
    saved=previous.parent/'curve.json'
    original=json.loads(saved.read_text()) if prior is not None else None
    choices=history_plan(hist,first,curve,prior,original)
    if choices is None:
        raise ValueError('History does not qualify for replication')
    choices.update(screen=digest(history_file),original_screen=digest(screen_file),curve=digest(curve_file),
                   previous=digest(previous) if prior is not None else None)
    if prior is not None:
        assert prior['plan']['screen']==choices['original_screen']
        assert prior['plan']['curve']==digest(saved)
        choices['original_curve']=digest(saved)
    save_plan(root,choices,history_file,curve_file,first_file=screen_file)


if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='freeze':
        freeze(root,Path(sys.argv[3]),Path(sys.argv[4]))
    elif sys.argv[2]=='history':
        freeze_history(root,Path(sys.argv[3]),Path(sys.argv[4]),Path(sys.argv[5]))
    elif sys.argv[2] in ('score','score-history'):
        wave=1 if sys.argv[2]=='score' else 2
        print(json.dumps(run(root,sys.argv[3],wave),allow_nan=False,indent=2))
    else:
        raise ValueError('Expected freeze or score')

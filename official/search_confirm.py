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
    assert choices['wave'] in (1,2,3) and (first_file is not None)==(choices['wave']!=1)
    if first_file is not None:
        data['original_screen']=first_file.read_bytes()
        validate_records(json.loads(data['original_screen']),curve)
    if choices['wave']==2 and choices['previous'] is not None:
        data['scored_screen']=screen_file.with_name('scoreScreen.json').read_bytes()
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
    assert wave in (1,2,3)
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
        if wave==2:
            assert p['classifier'] is None and p['first_seeds']==[74,76] and p['method']=='history'
            if p['previous'] is not None:
                assert p['previous']==digest(root/'search45/wave1/choice.json')
                record=folder/'scored_screen.json'
                assert digest(record)==p['scored_screen']
                base=json.loads((folder/'original_screen.json').read_text())
                assert p['prior_score']==prior_score(root,base,record)
            else:
                assert p['prior_score']==score_tables(root)[1]
        else:
            from score_split import SWEEP,scales
            assert p['method']=='score' and p['classifier']==SAFETY and p['first_seeds']==[78,80]
            assert p['capacity']==SWEEP and p['scales']==scales()
            candidate=json.loads((folder/'screen.json').read_text())
            original=json.loads((folder/'original_screen.json').read_text())
            assert p['net']==score_gain(candidate,original)
        assert p['updates']==1000 and p['net']>0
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


PILOT_DIGESTS=(
    ('d7fbd8d0026eaed7e79a2e81e75902eacdaf24f83fcd85f68725aa57bf011fc4',
     'ef4c4fae6071c74a9fece926c44bd8ebaeb95dca4cfd90bb5c8779ea99668b81'),
    ('fea9df9d4d4aab3fc403a84028b78dcbed8df43543f630a32fe6116d62b6315c',
     'd17d8bef3cf8d467700fef21380da975f7cef37fb8ff2bbafbd3a53009bdc717'),
)


def retired_pilots(root,expected=PILOT_DIGESTS):
    """Require both nodes' actual pilot catalogs, even with identical worker seeds."""
    rel=Trial('ordinary',970,36).folder(Path('target20'))
    entries={}
    for base in (root,root/'retired/node1',root/'retired/node2'):
        pair=[base/rel/f'catalog-{k}.pt' for k in (970,971)]
        if base!=root and not any(p.is_file() for p in pair):
            continue
        assert all(p.is_file() for p in pair)
        stamp=tuple(digest(p) for p in pair)
        assert stamp in expected and stamp not in entries
        entries[stamp]=pair
    assert len(entries)==len(expected)
    return [path for stamp in expected for path in entries[stamp]]


def score_tables(root):
    """Archive four fresh training catalogs and four evaluation banks when wave 3 ran."""
    from prior_tables import additional
    prior=root/'search45/wave3'
    paths=[]
    if prior.exists():
        _,p,ts=locked(root,digest(prior/'choice.json'),3)
        paths.extend(prior/str(s)/'bank.pt' for s in p['evaluation_seeds'])
        for t in (ts['c1'],ts['c2']):
            paths.extend(t.folder(root/'target20')/f'catalog-{s}.pt' for s in t.seeds)
    return paths,additional(prior,paths)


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
    if trials['m1'].name in ('score','history'):
        old.extend(retired_pilots(root))
    else:
        old.extend(smoke.folder(target)/f'catalog-{s}.pt' for s in smoke.seeds)
    paths.extend(x for x in old if x.is_file())
    paths.extend(target/'checkA'/f'catalog-{s}.pt' for s in (966,967))
    fresh=target/'valueReplay/live-968/catalog-968.pt'
    if fresh.is_file():
        paths.append(fresh)
    method=trials['m1'].name
    if method in ('history','score'):
        # Wave numbers name protocols. Per-action splitting runs before history.
        from prior_tables import require
        prior=root/'search45/wave1'
        _,p,ts=locked(root,digest(prior/'choice.json'),1)
        paths.extend(prior/str(s)/'bank.pt' for s in p['evaluation_seeds'])
        for t in (ts['c1'],ts['c2']):
            paths.extend(t.folder(target)/f'catalog-{s}.pt' for s in t.seeds)
        paths.extend(root/'balanced20'/name/'panel.pt' for name in ('forkMain','forkUniform','forkSmoke'))
        require([digest(path) for path in paths])
        if method=='history':
            paths.extend(score_tables(root)[0])
    return paths


def distinct(info,refs,catalogs,tables):
    """Each new training catalog and evaluation table must also be fresh relative to history."""
    forbidden=set()
    def insert(path,fresh):
        data=load(path)
        if path.name=='panel.pt' and not fresh:
            data=data['bank']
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


def history_check(root,stamp,p,trials,*,evaluation=True):
    """Keep the original history lock and also exclude intervening admissions."""
    import slate_confirm as ledger
    assert p['wave']==2 and p['method']=='history'
    assert dict(ledger.ADMITTED)[2]==stamp
    refs,prior=ledger.history(root,2)
    assert [item['wave'] for item in prior]==[3,4] and len(refs)==56
    plan=dict(p,prior=prior,reference_tables=[digest(path) for path in refs])
    checked=ledger.disjoint(root,plan,trials,evaluation=evaluation)
    assert checked['previous'][0]==dict(p['prior_score'],wave=3)
    assert len(checked['reference_tables'])==72
    assert checked['independent_tables']==(4 if evaluation else 0)
    return checked


def run(root,stamp,wave=1):
    folder,p,trials=locked(root,stamp,wave)
    records=[]
    samples=[]
    slots=[]
    if wave==2:
        checks=history_check(root,stamp,p,trials)
    else:
        checks=disjoint(root,trials,[folder/str(s) for s in p['evaluation_seeds']])
    models,details=trained(root,trials)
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


def score_gain(candidate,screen):
    """Bind the per-step screen to both actual training runs and the prior shared control."""
    from score_split import SWEEP,scales
    assert candidate['selection_only'] and candidate['updates']==1000
    assert candidate['evaluation']['bank']==screen['evaluation']['bank']==SCREEN
    assert candidate['training']['ordinary']==screen['training']['ordinary']
    ordinary=candidate['training']['ordinary']
    trial=candidate['training']['score']
    pair(ordinary,trial)
    assert trial['start']==START and trial['entropy']==0. and trial['updates']==1000
    assert trial['scale_sha']==SWEEP and trial['score_scales']==scales()
    assert trial['path_limit']==32 and trial['period']==1
    m=candidate['evaluation']['models']
    for name in ('ordinary','start','ordinary_default'):
        assert m[name]==screen['evaluation']['models'][name]
    for name in ('score','ordinary'):
        assert candidate['training'][name]['stem']==Trial(name,66,1000).stem
        assert candidate['training'][name]['model']['sha']==m[name]['sha']
    gain=m['score']['success']-m['ordinary']['success']
    assert candidate['net']=={'score':gain} and candidate['nomination']==('score' if gain>0 else None)
    return gain


def prior_score(root,original,record):
    """Decide whether wave 3 must exist from its measured screen, before reading the archive."""
    assert record.is_file()
    gain=score_gain(json.loads(record.read_text()),original)
    folder=root/'search45/wave3'
    assert (gain>0)==folder.is_dir()
    if gain>0:
        assert digest(folder/'screen.json')==digest(record)
    _,prior=score_tables(root)
    assert (gain>0)==(prior is not None)
    return prior


def history_plan(history,screen,curve,prior,original=None,*,scored=False):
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
    if scored:
        from score_split import SWEEP,scales
        net=score_gain(history,screen)
        if net<=0:
            return None
        return dict(wave=3,method='score',control='ordinary',updates=1000,entropy=0.,
                    start=START,classifier=SAFETY,first_seeds=[78,80],net=net,capacity=SWEEP,
                    scales=scales(),evaluation_seeds=[2453000+i*100 for i in range(4)])
    net=m['history']['success']-m['ordinary']['success']
    assert history['net']=={'history':net}
    assert history['nomination']==('history' if net>0 else None)
    if net<=0:
        return None
    return dict(wave=2,method='history',control='ordinary',updates=1000,entropy=0.,
                start=START,classifier=None,first_seeds=[74,76],net=net,
                evaluation_seeds=[2452000+i*100 for i in range(4)])


def freeze_history(root,history_file,screen_file,curve_file,*,scored=False):
    previous=root/'search45/wave1/choice.json'
    # Recompute any previous confirmation and log its digest before opening more data.
    prior=run(root,digest(previous)) if previous.is_file() else None
    hist,first,curve=[json.loads(p.read_text()) for p in (history_file,screen_file,curve_file)]
    saved=previous.parent/'curve.json'
    original=json.loads(saved.read_text()) if prior is not None else None
    choices=history_plan(hist,first,curve,prior,original,scored=scored)
    if choices is None:
        raise ValueError('Candidate does not qualify for replication')
    choices.update(screen=digest(history_file),original_screen=digest(screen_file),curve=digest(curve_file),
                   previous=digest(previous) if prior is not None else None)
    if prior is not None:
        assert prior['plan']['screen']==choices['original_screen']
        assert prior['plan']['curve']==digest(saved)
        choices['original_curve']=digest(saved)
    if not scored:
        if prior is not None:
            record=history_file.with_name('scoreScreen.json')
            choices['prior_score']=prior_score(root,first,record)
            choices['scored_screen']=digest(record)
        else:
            choices['prior_score']=score_tables(root)[1]
    save_plan(root,choices,history_file,curve_file,first_file=screen_file)


if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='freeze':
        freeze(root,Path(sys.argv[3]),Path(sys.argv[4]))
    elif sys.argv[2] in ('history','per-step'):
        freeze_history(root,Path(sys.argv[3]),Path(sys.argv[4]),Path(sys.argv[5]),
                       scored=sys.argv[2]=='per-step')
    elif sys.argv[2] in ('score','score-history','score-per-step'):
        wave=('score','score-history','score-per-step').index(sys.argv[2])+1
        print(json.dumps(run(root,sys.argv[3],wave),allow_nan=False,indent=2))
    else:
        raise ValueError('Expected freeze or score')

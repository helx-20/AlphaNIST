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
    lock=root/'search45'/f"wave{choices['wave']}"
    lock.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (lock/'choice.json').open('x') as out:
        print(json.dumps(choices,allow_nan=False,indent=2),file=out)
    print('SEARCH_FROZEN',choices['method'],choices['updates'],digest(lock/'choice.json'))


def locked(root,stamp):
    folder=root/'search45'/'wave1'
    lock=folder/'choice.json'
    assert len(stamp)==64 and digest(lock)==stamp
    p=json.loads(lock.read_text())
    assert p['start']==START and p['classifier']==SAFETY and p['wave']==1
    assert p['first_seeds']==[70,72] and p['evaluation_seeds']==[2451000+i*100 for i in range(4)]
    trials={}
    for i,s in enumerate(p['first_seeds'],1):
        t=Trial(p['method'],s,p['updates'])
        assert t.arm=='tree' and p['entropy']==t.entropy and p['control']==t.control.name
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
    for t in trials.values():
        if t.arm=='control':
            paths.extend(t.folder(target)/f'catalog-{s}.pt' for s in t.seeds)
    return paths


def disjoint(root,trials,folders):
    refs=references(root,trials)
    info=load(root/'validation8741/bank.pt')['info']
    forbidden=set()
    for path in refs:
        v=load(path)
        assert v['info']==info
        forbidden.update(keys(v))
    size=len(forbidden)
    for folder in folders:
        data=load(folder/'bank.pt')
        assert data['info']==info
        current=keys(data)
        assert len(current)==8192 and not (forbidden&current)
        forbidden.update(current)
    return dict(reference_tables=[digest(path) for path in refs],distinct_reference_states=size,
                independent_tables=len(folders),new_states=len(forbidden)-size)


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
        if t.arm=='control':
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


def run(root,stamp):
    folder,p,trials=locked(root,stamp)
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


if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='freeze':
        freeze(root,Path(sys.argv[3]),Path(sys.argv[4]))
    elif sys.argv[2]=='score':
        print(json.dumps(run(root,sys.argv[3]),allow_nan=False,indent=2))
    else:
        raise ValueError('Expected freeze or score')

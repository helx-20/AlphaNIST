"""Pair one restored-entropy restart with the archived zero-entropy control."""
from ast import literal_eval
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from adaptive_audit import rows
from entropy_code import build,LOCK,OLD,VERSIONS
from extension_source import parent
from five_banks import OLD as START
from joint_compare import verified
from light_report import STEPS,checkpoint
from search_trial import Trial
from state_risk import digest,load
from warm_entropy import configuration


SOURCE='316be4e26c3d359d8d55a53c4a14af15430acd56ec829d58908885493248680a'
HOME=Path('entropy60')
SCHEDULE={36:974,5000:68}


def names(n):
    first=SCHEDULE[n]
    return f'ExtendOrdinaryS{first}U{n}',f'EntropyOrdinaryS{first}U{n}'


def source():
    p=Path('entropySource60.json')
    assert digest(p)==SOURCE and build(HOME)==json.loads(p.read_bytes())
    return SOURCE


def reference(root,n):
    zero,_=names(n)
    p=Path(zero+'.json')
    assert digest(p)==OLD[n] and digest(root/'search45/wave1/choice.json')==LOCK
    d=json.loads(p.read_bytes())
    assert d['start']==START and digest(p.with_suffix('.log'))==d['log']
    trial=Trial('ordinary',SCHEDULE[n],n,1000)
    assert trial.stem==zero and d['stem']==zero and d['entropy']==0.
    model,lr=parent(root/'target20',trial,LOCK)
    assert digest(model)==START and d['initial_lr']==lr
    return d


def check_prefix(lines,base,n,on):
    """The first rollout precedes the entropy term's first gradient."""
    seed=SCHEDULE[n]
    arm=names(n)[int(on)]
    entropy=.006 if on else 0.
    def get(tag):
        return sorted(rows(lines,tag))
    assert get('CAP')==['0.0']*2 and len(get('FIVE_OFFICIAL'))==2
    assert not any(get(k) for k in ('SOLVER_FAULT','SPLIT_TOTAL','FIVE_FAILURE','PROTECT_POOL','SCORE_START'))
    ranks=base['ranks']
    seeds=[seed,seed+1]
    assert [q['seed'] for q in ranks]==seeds
    assert get('SAMPLER')==[f'{s} BalancedVariantScore 5 7' for s in seeds]
    assert get('SEARCH_START')==[f'{arm} {s} {entropy} {n}' for s in seeds]
    assert get('LIGHT_START')==[f'control {s} 54001 0.995 0.9 {entropy} 0.01' for s in seeds]
    assert get('EXTEND_START')==[f'{arm} {s} {66+i} {LOCK}' for i,s in enumerate(seeds)]
    assert get('PPO_REDUCTION')==[f'{s} loss rollout' for s in seeds]
    assert get('TARGET_START')==['control {seed} {bank} {initial} 0.0 0 age_zero'.format(**r) for r in ranks]
    x=get('CONTINUE')
    assert len(x)==2 and x[0]==x[1]
    p,tail=x[0].split(' next ')
    assert digest(Path(p))==START and tail==f"54001 lr {base['initial_lr']} fresh reset statistics"
    audit,=[q for q in get('AUDIT') if q.startswith('32 ')]
    a,b=audit[3:].split(' lr ')
    first=literal_eval(a)
    assert len(first)==5 and first[0]==first[4]==0 and float(b)==base['initial_lr']
    return dict(audit=first,lr=float(b),target=get('TARGET_START'),same_age_zero=True,
                entropy=entropy,parent=START,seeds=seeds,catalogs=[66,67])


def compare_prefix(root,n):
    base=reference(root,n)
    a,b=[Path(k+'.log').read_text().splitlines() for k in names(n)]
    zero=check_prefix(a,base,n,False)
    on=check_prefix(b,base,n,True)
    assert all(on[k]==zero[k] for k in zero if k not in ('entropy','audit'))
    return dict(**on,zero_audit=zero['audit'],matching_counts=on['audit']==zero['audit'])


def replay(root,n,on):
    prefix=HOME/VERSIONS[int(on)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
             PYTHONPATH=str(prefix.resolve()))
    cmd=[str(Path('pyfast').resolve()),str(prefix/'search_training.py'),str(root/'target20'),
         'ordinary',str(SCHEDULE[n]),str(n),'1000']
    raw=subprocess.check_output(cmd,env=env)
    p=Path(names(n)[int(on)]+'.json')
    assert p.read_bytes()==raw
    return json.loads(raw)


def pair(root,n):
    prefix=compare_prefix(root,n)
    results,paths=[],[]
    for j,stem in enumerate(names(n)):
        x=replay(root,n,bool(j))
        path=Path(stem+'.log')
        model=verified(path,54000+n,offset=1000)
        assert x['stem']==stem and x['arm']=='control' and x['name']=='ordinary'
        assert x['start']==START and x['updates']==n and x['log']==digest(path)
        assert x['solver_faults']==0 and x['total']['steps']==STEPS*n
        assert x['entropy']==(.006 if j else 0.) and x['initial_lr']==prefix['lr']
        assert x['model']==checkpoint(model,1000+n,x['entropy'])
        assert len(x['trace'])==(1 if n==36 else 25)
        assert all(t['prefix_events']==t['prefix_copies']==0 for t in x['trace'])
        results.append(x)
        paths.append(model)
    zero,on=results
    assert zero['model']['sha']!=on['model']['sha']
    params=configuration(paths[1],paths[0])
    ranks=[]
    for u,v in zip(zero['ranks'],on['ranks'],strict=True):
        keys=('seed','initial','bank','material')
        assert all(u[k]==v[k] for k in keys)
        ranks.append({k:u[k] for k in keys})
        batches=[]
        for stem,meta in zip(names(n),(u,v),strict=True):
            p=root/'target20'/'search'/stem/f"control-{meta['seed']}.pt"
            assert digest(p)==meta['record']
            worker=load(p)
            assert worker['ticks']==32*n and worker['proposal'] is None
            assert torch.equal(worker['p'],worker['q']) and worker['first'].shape==(4096,)
            batches.append(worker['first'])
        assert torch.equal(*batches)
    records=[digest(Path(s+'.json')) for s in names(n)]
    return dict(source=source(),prefix=prefix,n=n,steps_per_arm=n*STEPS,ranks=ranks,
                matched_first_slots=8192,configuration=params,records=records,
                final_models=[x['model']['sha'] for x in results],
                actual_training=[x['total'] for x in results])


if __name__=='__main__':
    _,directory,n,mode=sys.argv
    n=int(n)
    root=Path(directory)
    torch.set_num_threads(2)
    assert mode in ('reference','running','pair')
    if mode=='reference':
        source()
        base=reference(root,n)
        assert base==replay(root,n,False)
        output=check_prefix(Path(names(n)[0]+'.log').read_text().splitlines(),base,n,False)
    elif mode=='running':
        output=compare_prefix(root,n)
    else:
        output=pair(root,n)
    print(json.dumps(output,indent=2,allow_nan=False))

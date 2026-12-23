"""Audit matched restarts from the 58k uniform-reset entropy checkpoint."""
from ast import literal_eval
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from adaptive_audit import rows
from entropy_code import VERSIONS
from entropy_training import source as entropy_source
from joint_compare import verified
from light_report import STEPS,checkpoint
from long_suite import BONUS,TAIL
from state_risk import digest,load
from tail_code import build
from tail_source import optimizer
from warm_entropy import configuration


HOME=Path('entropyTail60')
SOURCE='544835248242a81845db4f8588ed62183413b65a1329bbd505e061080eee6a20'
SEEDS={36:980,1000:680}


def stem(arm,n):
    assert arm in VERSIONS
    return f'Tail{arm.capitalize()}S{SEEDS[n]}U{n}'


def source():
    path=Path('tailSource60.json')
    assert digest(path)==SOURCE and build(HOME)==json.loads(path.read_bytes())
    assert [stem(k,1000) for k in VERSIONS]==list(TAIL.values())
    return SOURCE


def base():
    stamp=Path('entropyPair5000.json')
    proof=json.loads(stamp.read_bytes())
    assert proof['source']==entropy_source() and proof['matched_first_slots']==8192
    p=Path(BONUS+'.json')
    assert proof['records'][1]==digest(p)
    train=json.loads(p.read_bytes())
    log=p.with_suffix('.log')
    assert train['log']==digest(log) and train['model']['sha']==proof['final_models'][1]
    assert train['updates']==5000 and train['entropy']==.006 and not train['solver_faults']
    model=verified(log,58000,offset=1000)
    prior=checkpoint(model,5000,.006)
    assert train['trace'][19]['updates']==5000 and prior['sha']==train['trace'][19]['sha']
    return model,dict(lock=digest(stamp),parent=prior,lr=optimizer(load(model)),
                      banks=[r['bank'] for r in train['ranks']])


def initial(lines,model,ref,arm,n):
    name=stem(arm,n)
    seeds=[SEEDS[n],SEEDS[n]+1]
    entropy=0. if arm=='zero' else .006
    def get(tag):
        return sorted(rows(lines,tag))
    assert get('CAP')==['0.0']*2 and len(get('FIVE_OFFICIAL'))==2
    assert not any(get(k) for k in ('SOLVER_FAULT','FIVE_FAILURE','SPLIT_TOTAL','SCORE_START'))
    assert get('SAMPLER')==[f'{s} BalancedVariantScore 5 7' for s in seeds]
    assert get('SEARCH_START')==[f'{name} {s} {entropy} {n}' for s in seeds]
    assert get('LIGHT_START')==[f'control {s} 58001 0.995 0.9 {entropy} 0.01' for s in seeds]
    assert get('EXTEND_START')==[f"{name} {s} {66+j} {ref['lock']}" for j,s in enumerate(seeds)]
    assert get('PPO_REDUCTION')==[f'{s} loss rollout' for s in seeds]
    targets=get('TARGET_START')
    for j,(s,q) in enumerate(zip(seeds,targets,strict=True)):
        tokens=q.split()
        assert tokens[:3]==['control',str(s),ref['banks'][j]]
        assert len(bytes.fromhex(tokens[3]))==32 and tokens[4:]==['0.0','0','age_zero']
    assert get('CONTINUE')==[f"{model} next 58001 lr {ref['lr']} fresh reset statistics"]*2
    audit,=[v for v in get('AUDIT') if v.startswith('32 ')]
    values,rate=audit[3:].split(' lr ')
    counts=literal_eval(values)
    assert counts[0]==counts[4]==0 and len(counts)==5 and float(rate)==ref['lr']
    return dict(arm=arm,entropy=entropy,seeds=seeds,targets=targets,first=counts)


def pair(root,n):
    model,ref=base()
    records=[]
    results=[]
    models=[]
    starts=[]
    for arm in VERSIONS:
        name=stem(arm,n)
        prefix=HOME/arm
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                 PYTHONPATH=str(prefix.resolve()))
        cmd=[str(Path('pyfast').resolve()),str(prefix/'search_training.py'),str(root/'target20'),
             'ordinary',str(SEEDS[n]),str(n),'5000']
        raw=subprocess.check_output(cmd,env=env)
        path=Path(name+'.json')
        assert raw==path.read_bytes()
        log=path.with_suffix('.log')
        lines=log.read_text().splitlines()
        start=initial(lines,model,ref,arm,n)
        d=json.loads(raw)
        assert d['log']==digest(log) and d['stem']==name and d['entropy']==start['entropy']
        assert d['initial_lr']==ref['lr'] and d['start']==ref['parent']['sha'] and not d['solver_faults']
        assert d['updates']==n and d['total']['steps']==STEPS*n and d['name']=='ordinary'
        assert [m['updates'] for m in d['trace']]==([5036] if n==36 else list(range(5200,6001,200)))
        dest,=[Path(v.split()[1]) for v in lines if v.startswith('VERIFIED ') and int(v.split()[2])==32*n]
        assert d['model']==checkpoint(dest,5000+n,start['entropy'])
        assert all(v['prefix_events']==v['prefix_copies']==0 for v in d['trace'])
        records.append(digest(path))
        results.append(d)
        starts.append(start)
        models.append(dest)
    assert starts[0]['targets']==starts[1]['targets']
    rank_proof=[]
    for rank,(a,b) in enumerate(zip(results[0]['ranks'],results[1]['ranks'],strict=True)):
        keys=('seed','material','bank','initial')
        assert all(a[k]==b[k] for k in keys)
        assert a['bank']==ref['banks'][rank] and a['seed']==SEEDS[n]+rank
        first=[]
        for d,r in zip(results,(a,b),strict=True):
            q=root/'target20/search'/d['stem']/f"control-{r['seed']}.pt"
            assert digest(q)==r['record']
            ledger=load(q)
            assert ledger['ticks']==32*n and ledger['proposal'] is None
            assert torch.equal(ledger['p'],ledger['q']) and ledger['first'].shape==(4096,)
            first.append(ledger['first'])
        assert torch.equal(*first)
        rank_proof.append({k:a[k] for k in keys})
    assert digest(models[0])!=digest(models[1])
    return dict(source=source(),reference=ref,n=n,steps_per_arm=STEPS*n,ranks=rank_proof,records=records,
                starts=starts,matching_counts=starts[0]['first']==starts[1]['first'],matched_first_slots=8192,
                configuration=configuration(models[1],models[0]),final_models=[digest(m) for m in models],
                actual_training=[d['total'] for d in results])


if __name__=='__main__':
    _,root,n,mode=sys.argv
    n=int(n)
    torch.set_num_threads(2)
    if mode=='pair':
        data=pair(Path(root),n)
    else:
        assert mode in VERSIONS
        model,ref=base()
        log=Path(stem(mode,n)+'.log')
        data=initial(log.read_text().splitlines(),model,ref,mode,n)
    print(json.dumps(data,indent=2,allow_nan=False))

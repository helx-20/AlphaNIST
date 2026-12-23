"""Check the original five-task adaptive sampler and the official PPO continuation."""
from ast import literal_eval
import json
import math
import re
from pathlib import Path
import sys

import numpy as np
import torch

from adaptive_launch import START_LR
from five_banks import OFFICIAL,BANKS,locate
from joint_compare import verified
from light_report import checkpoint
from state_risk import check_disjoint,digest,load


def stem(n):
    return {36:'AdaptiveS978U36',5000:'AdaptiveS68U5000'}[n]


def rows(lines,name):
    if name=='CAP':
        # A second rank can write its cap just after a progress bar without a newline.
        prefix=r'reset_accumulator: +[0-9]{1,3}%\|[^|]*\| +[0-9]+/8192 \[[^\]]*(?:it/s|s/it)\]'
        values=[]
        for x in lines:
            if 'CAP ' not in x:
                continue
            match=re.fullmatch('(?:'+prefix+r')?CAP (\S+)',x)
            assert match is not None,'unexpected CAP record'
            values.append(match[1])
        return values
    return [x[len(name)+1:] for x in lines if x.startswith(name+' ')]


def partition(lines,n):
    def lookup(tag):
        return [(int(x.split()[0]),literal_eval(x.split(' ',1)[1])) for x in rows(lines,tag)]
    entries=lookup('FIVE_WINDOW')
    stats=lookup('RISK_WINDOW')
    assert [i for i,_ in stats]==[i for i,_ in entries]==list(range(3200,n*32+1,3200))
    windows=[]
    for (t,q),(_,u) in zip(entries,stats,strict=True):
        x=np.asarray(q)
        assert x.shape==(5,5) and (x==x.astype(int)).all() and (x>=0).all()
        assert x[:,0].sum()==3200*8192 and len(u)==5
        for (steps,done,clean,safety,assembled),v in zip(x,u,strict=True):
            assert steps==v['steps']==v['weighted_steps']==v['step_ess']
            assert done==v['done']==v['done_ess']
            assert done-clean==v['failed']==v['weighted_failed']
            assert v['min_w']==v['mean_w']==1.
            assert 0<=clean<=assembled<=clean+safety<=done<=steps
        windows.append(dict(at=54000+t//32,by_task=x.astype(int).tolist()))
    return windows


def initial(first,seed):
    assert first['seed']==seed and first['lr']==START_LR and first['model']==OFFICIAL
    assert first['observations']==8650883072 and first['adam']==1080020
    assert first['completed']==first['missing']==0 and first['rates']==[0.,0.]
    for k in ('min_age','max_age','nonzero','distinct','completed','missing','seed','observations','adam'):
        assert type(first[k]) is int
    for k in ('first','catalog'):
        assert len(first[k])==5 and all(type(v) is int and v>=0 for v in first[k])
    assert min(first['catalog'])>0
    assert sum(first['first'])==4096 and sum(first['catalog'])==8192
    assert 0<=first['min_age']<first['max_age']<350 and 0<first['nonzero']<=4096
    assert (first['min_age']>0)==(first['nonzero']==4096)
    assert 0<first['distinct']<=4096
    assert sum(min(a,b) for a,b in zip(first['first'],first['catalog']))>=first['distinct']
    assert sum(v>0 for v in first['first'])<=first['distinct']
    assert all(len(bytes.fromhex(first[k]))==32 for k in ('bank','slots','age'))


def verify(root,n):
    tag=stem(n)
    parent,sha,parent_log=locate('original','official')
    assert sha==OFFICIAL==checkpoint(parent,1000)['sha']
    state=load(parent)
    assert state['optimizer_state_dict']['param_groups'][0]['lr']==START_LR
    log=Path(tag+'.log')
    records=log.read_text().splitlines()
    get=lambda k:rows(records,k)
    assert get('CAP')==['0.0']*2 and len(get('FIVE_OFFICIAL'))==2
    assert get('CONTINUE')==[f'{parent} next 54001 lr {START_LR} fresh reset statistics']*2
    assert not any(get(k) for k in ('RISK_START','TARGET_START','SEARCH_START','LIGHT_START','PPO_REDUCTION',
                                    'SPLIT_FINAL','RISK_TRACE','SOLVER_FAULT','RISK_SUPPORT'))
    seeds=[978,979] if n==36 else [68,69]
    assert sorted(get('SAMPLER'))==[f'{s} BalancedVariantScore 5 7' for s in seeds]
    first=sorted(map(json.loads,get('ADAPTIVE_FIRST')),key=lambda r:r['seed'])
    previous=None
    for s,x in zip(seeds,first,strict=True):
        initial(x,s)
        p=root/'adaptive58'/tag/f'catalog-{s}.pt'
        assert digest(p)==x['bank']
        bank=load(p)
        assert torch.bincount(bank['cells'].long()%5,minlength=5).tolist()==x['catalog']
        for key,stamp in BANKS.items():
            ref=root/'fiveBanks'/str(key)/'bank.pt'
            assert digest(ref)==stamp
            check_disjoint(bank,load(ref))
        if previous is not None:
            check_disjoint(bank,previous)
        previous=bank
    assert all(first[0][k]!=first[1][k] for k in ('bank','slots','age'))
    windows=partition(records,n)
    audits=[]
    for i,v in enumerate(get('AUDIT'),1):
        t,rest=v.split(' ',1)
        counts,lr=rest.split(' lr ')
        q=literal_eval(counts)
        assert int(t)==i*32 and q[0]==0 and len(q)==5
        assert math.isfinite(float(lr)) and float(lr)>0
        audits.append((q,float(lr)))
    assert len(audits)==n and audits[0][1]==START_LR
    assert get('TRAIN_END')==[f'{n*32} {audits[-1][0]}']
    trace=[]
    for delta in ([36] if n==36 else range(200,5001,200)):
        it=54000+delta
        file=verified(log,it,offset=1000)
        cfg=checkpoint(file,1000+delta)
        agent=(file.parent/'params'/'agent.yaml').read_text().splitlines()
        assert 'init_at_random_ep_len: true' in agent
        trace.append(dict(updates=it-53000,**cfg))
    assert len(get('VERIFIED'))==len(trace)==len(get('STAGED'))
    total=dict(steps=n*8192*32,done=audits[-1][0][1])
    if windows:
        y=np.asarray([v['by_task'] for v in windows])
        assert np.cumsum(y[:,:,1].sum(axis=1)).tolist()==[x[0][1] for x in audits[99::100]]
        steps,done,clean,unsafe,_=y.sum((0,1)).tolist()
        assert steps==total['steps'] and done==total['done']
        total.update(clean=clean,safety=unsafe,timeout=done-clean-unsafe)
    return dict(stem=tag,parent=sha,parent_log=parent_log,log=digest(log),seeds=seeds,
                first=first,windows=windows,total=total,trace=trace,solver_faults=0,
                lr_min=min(v for q,v in audits),lr_max=max(v for q,v in audits))


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

"""Resolve the common 58k optimizer from the audited 54k to 59k entropy run."""
import json
from pathlib import Path
import sys
import torch

from joint_compare import verified
from light_report import checkpoint
from search_trial import Trial,START
from state_risk import digest,load


PARENT='EntropyOrdinaryS68U5000'
BASE='89e70245a565f148c071c4b3b1be220e5016657e2b49be0f3704335e48fe84e1'
CODE='316be4e26c3d359d8d55a53c4a14af15430acd56ec829d58908885493248680a'


def optimizer(model):
    opt=model['optimizer_state_dict']
    ids=[k for g in opt['param_groups'] for k in g['params']]
    assert len(ids)==len(set(ids))==45 and set(ids)==set(opt['state'])
    rates={g['lr'] for g in opt['param_groups']}
    assert len(rates)==1 and 0<min(rates)<1
    for state in opt['state'].values():
        assert state['step']==1160020
        a,b=state['exp_avg'],state['exp_avg_sq']
        assert a.shape==b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
        assert (b>=0).all()
    return float(min(rates))


def parent(root,trial,stamp):
    assert trial.offset==5000 and trial.name=='ordinary' and trial.catalogs==(66,67)
    match=Path('entropyPair5000.json')
    assert digest(match)==stamp
    paired=json.loads(match.read_bytes())
    assert paired['source']==CODE and paired['n']==5000 and paired['matched_first_slots']==8192
    prior=Path(PARENT+'.json')
    assert digest(prior)==paired['records'][1]
    r=json.loads(prior.read_bytes())
    log=Path(PARENT+'.log')
    assert r['stem']==PARENT and r['start']==BASE and r['arm']=='control'
    assert not r['solver_faults'] and r['entropy']==.006 and r['updates']==5000
    assert r['model']['sha']==paired['final_models'][1] and digest(log)==r['log']
    assert [q['updates'] for q in r['trace']]==list(range(1200,6001,200))
    entry=r['trace'][19]
    assert entry['updates']==5000 and r['total']['steps']==1310720000
    model=verified(log,58000,offset=1000)
    info=checkpoint(model,5000,.006)
    assert entry['sha']==info['sha'] and entry['arm']==info['arm_std'] and entry['grip']==info['gripper_std']
    for seed,rank in zip(trial.catalogs,r['ranks'],strict=True):
        name=f'catalog-{seed}.pt'
        assert digest(root/'runA'/name)==digest(root/'search'/PARENT/name)==rank['bank']
        data=load(root/'runA'/name)
        assert rank['seed']==seed+2 and data['seed']==seed and data['material']==rank['material']
    return model,optimizer(load(model))


def probe(root,trial,model,seed,stamp):
    expected,_=parent(root,trial,stamp)
    assert Path(model).resolve(strict=True)==expected.resolve(strict=True)
    source=Path(Path('stable.path').read_text().strip())
    assert digest(source)==START and source.name=='model_53000.pt'
    catalog=trial.catalogs[trial.seeds.index(seed)]
    f=f'catalog-{catalog}.pt'
    assert digest(trial.folder(root)/f)==digest(root/'runA'/f)
    return source,catalog


if __name__=='__main__':
    _,directory,seed,count,stamp,act=sys.argv
    assert act in ('prepare','check')
    root=Path(directory)
    t=Trial('ordinary',int(seed),int(count),5000)
    p,_=parent(root,t,stamp)
    if act=='prepare':
        t.prepare(root)
    t.check(root)
    print(t.stem,t.arm,t.folder(root),p)

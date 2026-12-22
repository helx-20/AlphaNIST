"""Resolve a selected zero-bonus 54k checkpoint and the original two catalogs."""
from pathlib import Path
import json
import sys

import torch

from joint_compare import verified
from light_report import checkpoint
from search_confirm import locked,plan
from search_trial import Trial,START
from state_risk import digest,load


def selected(root,stamp):
    folder,p,_=locked(root.parent,stamp)
    screen=json.loads((folder/'screen.json').read_text())
    curve=json.loads((folder/'curve.json').read_text())
    proposal=plan(screen,curve)
    assert proposal and all(p[k]==v for k,v in proposal.items())
    assert p['updates']==1000 and p['entropy']==0. and p['method'] in ('split','mean')
    assert p['control']=='ordinary' and p['method']==screen['nomination']
    return screen


def optimizer(model):
    opt=model['optimizer_state_dict']
    ids=[k for g in opt['param_groups'] for k in g['params']]
    assert len(ids)==len(set(ids))==45 and set(ids)==set(opt['state'])
    rates={g['lr'] for g in opt['param_groups']}
    assert len(rates)==1 and 0<min(rates)<1
    for state in opt['state'].values():
        assert int(state['step'])==1080020
        a,b=state['exp_avg'],state['exp_avg_sq']
        assert a.shape==b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
        assert (b>=0).all()
    return float(min(rates))


def parent(root,trial,stamp):
    assert trial.offset==1000
    screen=selected(root,stamp)
    assert trial.name in ('ordinary',screen['nomination'])
    prior=Trial(trial.name,66,1000)
    ref=screen['training'][trial.name]
    assert ref['stem']==prior.stem and ref['arm']==trial.arm and ref['start']==START
    log=Path(prior.stem+'.log')
    assert digest(log)==ref['log'] and ref['entropy']==0. and ref['solver_faults']==0
    model=verified(log,54000)
    assert checkpoint(model,1000,0.)==ref['model']
    assert ref['model']['sha']==screen['evaluation']['models'][trial.name]['sha']
    for seed,rank in zip(trial.catalogs,ref['ranks'],strict=True):
        f=f'catalog-{seed}.pt'
        assert digest(root/'runA'/f)==digest(prior.folder(root)/f)==rank['bank']
        data=load(root/'runA'/f)
        assert data['seed']==rank['seed']==seed and data['material']==rank['material']
    return model,optimizer(load(model))


def probe(root,trial,model,seed,stamp):
    """Only the frozen classifier uses the 53k identity. PPO restores the arm's 54k."""
    expected,_=parent(root,trial,stamp)
    assert Path(model).resolve(strict=True)==expected.resolve(strict=True)
    source=Path(Path('stable.path').read_text().strip())
    assert digest(source)==START and source.name=='model_53000.pt'
    catalog=trial.catalogs[trial.seeds.index(seed)]
    f=f'catalog-{catalog}.pt'
    assert digest(trial.folder(root)/f)==digest(root/'runA'/f)
    return source,catalog


if __name__=='__main__':
    root=Path(sys.argv[1])
    t=Trial(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),1000)
    p,_=parent(root,t,sys.argv[5])
    assert len(sys.argv)==7 and sys.argv[6] in ('prepare','check')
    if sys.argv[6]=='prepare':
        t.prepare(root)
    t.check(root)
    print(t.stem,t.arm,t.folder(root),p)

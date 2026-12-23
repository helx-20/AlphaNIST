"""Rescore stored streams with the pretraining model and each online update.

These are older policies on a separate catalog. No new trajectories are
simulated and no score from this analysis is used to change the running trial.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from advantage_check import sha_file
from drift_plan import CLOCK,HORIZON,LANES,ROUNDS,TICKS,WARM
from five import TASKS
from light_split import plan
from refresh_audit import PRETRAINED
from refresh_fit import signature,top
from search_confirm import keys
from state_risk import Risk,digest,load,predict
from timing_report import link


def models(root,count):
    assert count in (1,2)
    d=root/'target20/search/RefreshMeanS68U5000'
    initial=root/'rollouts/StableEqual20.pt'
    assert digest(initial)==PRETRAINED
    state=load(initial)['model']
    nets={}
    hashes={}
    for name in ('base','at55','at57')[:count+1]:
        file=initial
        if name!='base':
            tick={'at55':32000,'at57':96000}[name]
            file=d/f'risk-{tick}.pt'
            packed=load(file)
            q=packed['summary']
            assert q==json.loads(file.with_suffix('.json').read_bytes()) and q['at']==tick
            assert q['previous']==signature(state) and q['current']==signature(packed['model'])
            for field in ('mu','sd'):
                assert torch.equal(state[field],packed['model'][field])
            state=packed['model']
        net=Risk(3)
        net.load_state_dict(state)
        assert signature(net.state_dict())==signature(state)
        nets[name]=net.eval()
        hashes[name]=dict(file=digest(file),parameters=signature(state))
    return nets,hashes


def catalog(root):
    d=root/'target20/search/RefreshMeanS68U5000'
    panel=root/'balanced20/forkMain/panel.pt'
    bank=load(panel)['bank']
    used=keys(bank)
    assert len(used)==8192
    rows=[]
    for j in (66,67):
        p=d/f'catalog-{j}.pt'
        k=keys(load(p))
        assert len(k)==8192 and k.isdisjoint(used)
        used.update(k)
        rows.append(digest(p))
    assert len(used)==24576
    return bank['cells'].long(),dict(panel=digest(panel),catalogs=rows,distinct=len(used))


def metrics(logits,d):
    """A uniform frame in a uniform completed episode, integrated over every frame."""
    ids=torch.from_numpy(d['index']).long()
    length=torch.from_numpy(d['length']).long()
    assert torch.equal(torch.bincount(ids),length)
    y=labels(d)[ids]
    groups=torch.from_numpy(d['task']).long()[ids]
    w=length[ids].double().reciprocal()
    assert abs(float(w.sum())-len(length))<1.e-6
    z=logits[d['t'],d['l']].double()
    assert z.shape==(len(y),3) and torch.isfinite(z).all()
    prob=z.softmax(1)[:,1]
    ce=cross_entropy(z,y,reduction='none')
    square=(prob-(y==1).double()).square()
    table=top(prob,y,w,groups)
    selected=sum(q['hit'] for q in table)
    amount=sum(q['mass'] for q in table)
    failures=sum(q['unsafe'] for q in table)
    assert abs(failures-float(d['safety'].sum()))<1.e-6
    return dict(log_loss=float(w@ce/w.sum()),safety_brier=float(w@square/w.sum()),
                top_rate=selected/amount,coverage=selected/failures if failures else None,tasks=table)


def labels(d):
    fail=torch.from_numpy(d['safety']).long()
    delay=torch.from_numpy(d['timeout']).long()
    assert (fail+delay<=1).all()
    return fail+2*delay


def periodic(d,tape,cells,scores,ticks):
    """One-step counterfactual at weight one, on all active lanes at each check."""
    age=tape[:,:,2].long()
    slot=tape[:,:,1].long()
    chosen=torch.zeros_like(age,dtype=torch.bool)
    available=torch.zeros_like(chosen)
    extras=torch.zeros_like(age)
    gen=torch.Generator().manual_seed(415627)
    for t in ticks:
        available[t]=age[t]>0
        a=plan(cells[slot[t]]%5,age[t],torch.ones(age.shape[1]),scores[t],gen,quota=100)
        chosen[t,a.src]=True
        extras[t,a.src]=a.fan-1
    assert not (chosen&~available).any()
    # Only after ranking, restrict to episodes with complete follow-up.
    index=torch.from_numpy(d['index']).long()
    y=labels(d)
    i=(d['t'],d['l'])
    def root_count(z):
        return torch.zeros_like(y).index_add_(0,index,z[i].long())
    n=root_count(chosen)
    e=root_count(extras)
    alive=root_count(available)>0
    assert ((n>0)<=alive).all() and (e>=n).all()
    group=torch.from_numpy(d['task']).long()
    def describe(keep):
        def split(q):
            return [int(q[keep&(y==k)].sum()) for k in range(3)]
        return dict(total=split(torch.ones_like(n)),eligible=split(alive),unique=split(n>0),
                    events=split(n),copies=split(e))
    return dict(all_lanes=int(chosen.sum()),all_copies=int(extras.sum()),
                cohort=describe(group>=0),tasks=[describe(group==k) for k in range(5)]),n>0


def overlap(a,b,y):
    def counts(mask):
        return torch.bincount(y[mask],minlength=3).tolist()
    return dict(both=counts(a&b),old_only=counts(a&~b),updated_only=counts(b&~a),neither=counts(~a&~b))


@torch.inference_mode()
def study(root,it,nets,cells):
    folder=root/'balanced20'/f'timing{it}'
    proof=json.loads(Path(__file__).with_name(f'timingFlow{it}.json').read_bytes())
    assert digest(folder/'stream.pt')==proof['source'] and sha_file(folder/'features.pt')==proof['features']
    raw=load(folder/'stream.pt')
    assert raw['config']==proof['settings'] and raw['signature']==proof['initial']
    assert raw['features']==proof['features'] and torch.equal(cells,raw['cells'])
    tape=raw['tape']
    d=link(tape.numpy(),cells.numpy(),raw['starts'],WARM,HORIZON)
    x=torch.load(folder/'features.pt',weights_only=True,mmap=True,map_location='cpu')
    assert x.shape==(TICKS,LANES,294) and tape.shape==(TICKS,LANES,6)
    y=labels(d)
    results={}
    masks={}
    ticks=range(WARM,WARM+CLOCK*ROUNDS,CLOCK)
    assert ticks[-1]==TICKS-HORIZON
    for name,net in nets.items():
        z=predict(net,x.view(-1,294)).view(TICKS,LANES,3)
        assert torch.isfinite(z).all()
        rank=z.softmax(-1)[...,1]
        if name=='base':
            error=float((rank-raw['scores'][...,0]).abs().max())
            assert error<=.002
        picked,masks[name]=periodic(d,tape,cells,rank,ticks)
        results[name]=dict(weighted=metrics(z,d),periodic=picked)
    assert len({v['periodic']['all_lanes'] for v in results.values()})==1
    assert len({v['periodic']['all_copies'] for v in results.values()})==1
    diffs={f'{a}_to_{b}':overlap(masks[a],masks[b],y)
           for j,b in enumerate(masks) for a in list(masks)[:j]}
    return dict(stream=proof['source'],features=raw['features'],base_gpu_max_error=error,
                frames=len(d['index']),episodes=len(y),outcomes=torch.bincount(y,minlength=3).tolist(),
                scores=results,selection_change=diffs)


def run(root,count):
    nets,hashes=models(root,count)
    cells,proof=catalog(root)
    return dict(threads=torch.get_num_threads(),diagnostic_only=True,models=hashes,banks=proof,
                tasks=list(TASKS),classes=['clean','safety','timeout'],
                policies={str(it):study(root,it,nets,cells) for it in (53000,54000)})


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

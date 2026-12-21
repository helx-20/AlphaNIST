"""Transport historical per-slot failure rates to fresh, constant-policy episodes."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from state_risk import digest,load
from target_reset import probabilities
from tree_slots import SLOT_FIELDS,summarize_slots
from warm_data import validate
from warm_replay import catalog


CAUSES=('safety','safety_after_5','timeout','failed')
DESIGNS=('safety','safety_cost','contact_adjusted_cost','any_cost')
PSEUDO=32


def score(cells,counts,design):
    """A task prior covers unseen slots. The supplied history predates the replay."""
    assert design in DESIGNS and counts.shape==(len(cells),len(SLOT_FIELDS))
    task=cells.long()%5
    def total(x):
        return x.new_zeros(5).scatter_add_(0,task,x)[task]
    steps,n,any_bad,safety,contact,_,early,_=counts.double().T
    assert (n<=steps).all() and (safety<=any_bad).all() and (any_bad<=n).all()
    assert (early<=contact).all() and (contact<=safety).all()
    bad=dict(safety=safety,safety_cost=safety,
             contact_adjusted_cost=safety-early,any_cost=any_bad)[design]
    prior=(total(bad)+1.)/(total(n)+100.)
    risk=(bad+PSEUDO*prior)/(n+PSEUDO)
    if design.endswith('_cost'):
        # The exposure includes unfinished episodes in the observed window.
        typical=(total(steps)+640.)/(total(n)+10.)
        duration=((steps+PSEUDO*typical)/(n+PSEUDO)).clamp(1.,350.)
        risk=risk/duration
    return risk.sqrt()


def factors(cells,counts):
    p,_=probabilities(cells)
    names=['uniform']
    ratios=[torch.ones_like(p)]
    for design in DESIGNS:
        value=score(cells,counts,design)
        for mix in (.25,.5):
            _,q=probabilities(cells,value,mix=mix)
            ratios.append(q/p)
            names.append(f'{design}_{int(mix*100)}')
    return names,torch.stack(ratios).numpy(),p.numpy()


def moments(mult,length,y):
    """Columns are equivalent per-10,000-action raw counts and first two moments."""
    r=np.asarray(mult,dtype=np.float64)
    assert y.ndim==2 and r.ndim==2 and y.shape[0]==r.shape[1]==len(length)
    assert (r>=.5-1.e-12).all() and np.isfinite(r).all()
    assert (length>=1).all() and np.isin(y,[0,1]).all()
    cost=r@length
    n=len(length)
    # Each rank gets an equal budget. Scale by expected actions per proposed start.
    raw=(r@y)/cost[:,None]
    mass=y.sum(0)[None,:]/cost[:,None]
    second=((1./r)@y)/cost[:,None]
    return dict(episodes=1.e4*n/cost,raw=1.e4*raw,mass=1.e4*mass,second=1.e4*second)


def delete_one(mult,length,y,slots):
    """Delete all starts from one observed slot, keeping history and proposals fixed."""
    _,idx=np.unique(slots,return_inverse=True)
    assert len(idx)==len(length)==len(y)
    def without(v):
        total=np.bincount(idx,weights=v)
        return total.sum()-total
    def matrix(r):
        return np.stack([without(r*c) for c in y.T],axis=1)
    cost=np.stack([without(r*length) for r in mult])[:,:,None]
    assert cost.shape[1]>1 and (cost>0).all()
    return dict(raw=1.e4*np.stack([matrix(r) for r in mult])/cost,
                mass=1.e4*matrix(np.ones_like(length))[None]/cost,
                second=1.e4*np.stack([matrix(1/r) for r in mult])/cost)


def uncertainty(full,deleted,names,rows):
    """Add the two independent rank contributions to log-ratio jackknife variances."""
    assert len(full)==len(deleted)==2
    def logs(v):
        assert (v>0.).all()
        return np.log(v/v[0:1])
    var={}
    for j in (0,1):
        combined={k:block+full[1-j][k][:,None] for k,block in deleted[j].items()}
        n=combined['raw'].shape[1]
        for key,log_ratio in [('raw',logs(combined['raw'])),
                              ('ess',2*logs(combined['mass'])-logs(combined['second']))]:
            var[key]=var.get(key,0.)+log_ratio.var(1)*(n-1)
    for i,name in enumerate(names):
        for j,k in enumerate(CAUSES):
            r=rows[name][k]
            for label,v in var.items():
                half=1.96*v[i,j]**.5
                r[label+'_interval']=(r[label+'_ratio']*np.exp([-half,half])).tolist()


def report(samples,names):
    """Pool weighted event counts and second moments before computing ESS."""
    pooled={k:np.mean([x[k] for x in samples],axis=0) for k in samples[0]}
    raw,mass,second=(pooled[k] for k in ('raw','mass','second'))
    assert np.array_equal(raw[0],mass[0]) and np.array_equal(mass[0],second[0])
    ess=mass**2/np.maximum(second,1.e-30)
    rows={}
    for i,name in enumerate(names):
        data=dict(episodes_per_10k=float(pooled['episodes'][i]),
                  cost_ratio=float(pooled['episodes'][0]/pooled['episodes'][i]))
        for j,k in enumerate(CAUSES):
            if not raw[0,j]:
                data[k]=None
                continue
            data[k]=dict(raw=float(raw[i,j]),first=float(mass[i,j]),second=float(second[i,j]),
                         ess=float(ess[i,j]),raw_ratio=float(raw[i,j]/raw[0,j]),
                         ess_ratio=float(ess[i,j]/ess[0,j]))
        rows[name]=data
    return rows


def rank(root,seed,smoke=False):
    assert seed in (66,67)
    origin=catalog(root,seed)
    historical=origin.parent/f'control-{seed}.pt'
    mode='smoke' if smoke else 'live'
    fresh=root/'target20/valueReplay'/f'{mode}-{seed}'/'index.pt'
    cat,hist,replay=map(load,(origin,historical,fresh))
    validate(replay,seed,cat,origin,mode)
    assert hist['bank']==digest(origin) and hist['seed']==seed and hist['mode']=='control'
    assert hist['ticks']==32000 and torch.equal(hist['p'],hist['q'])
    slots=hist['slots']
    summarize_slots(slots,seed-66)
    assert torch.equal(slots['cells'],cat['cells'])
    counts=slots['counts'].sum(0)
    assert counts[:,0].sum()==4096*32000
    names,all_ratios,p=factors(cat['cells'],counts)
    rows=replay['rows']
    length=rows['length'].numpy().astype(float)
    y=torch.stack([rows['safety'],rows['safety']&(rows['length']>5),rows['timeout'],rows['failed']],1).numpy().astype(float)
    r=all_ratios[:,rows['slot'].numpy()]
    stat=moments(r,length,y)
    details=report([stat],names)
    for i,name in enumerate(names):
        mult=all_ratios[i]
        details[name].update(min_weight=float(1./mult.max()),max_weight=float(1./mult.min()),
                             start_ess_ratio=float(1./(p/mult).sum()),observed_ratio=float(r[i].mean()))
    rank_info=dict(history=digest(historical),catalog=digest(origin),replay=digest(fresh),
                   historical_episodes=int(counts[:,1].sum()),historical_safety=int(counts[:,3].sum()),
                   starts=len(length),steps=int(length.sum()),observed=y.sum(0).astype(int).tolist(),designs=details)
    return names,stat,rank_info,delete_one(r,length,y,rows['slot'].numpy())


def run(root):
    data=[rank(root,k) for k in (66,67)]
    assert data[0][0]==data[1][0]
    stats=[x[1] for x in data]
    rows=report(stats,data[0][0])
    uncertainty(stats,[x[3] for x in data],data[0][0],rows)
    return dict(history_updates=1000,prior_episodes=PSEUDO,causes=list(CAUSES),ranks=[x[2] for x in data],
                per_10k=rows)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

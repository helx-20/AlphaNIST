"""Separate signed policy movement from smaller Gaussian scales on fixed inputs."""
import json
from pathlib import Path
import sys

import torch

from actor_audit import inputs,inference,network
from five_banks import BASE,locate
from guard import limits
from joint_compare import verified
from refresh_training import NAMES
from state_risk import digest,load


def wrist(x,bound):
    """Rows are consecutive snapshots, columns are the same observations."""
    assert x.ndim==2 and len(x)>2 and x.shape[1]>0 and torch.isfinite(x).all() and bound>0.
    steps=x[1:]-x[:-1]
    diff=x[-1]-x[0]
    travel=steps.abs().sum(0)
    path=float(travel.sum())
    events=steps[1:]*steps[:-1]
    moving=steps.ne(0).all(0)
    def describe(t):
        return dict(mean=float(t.mean()),absolute=float(t.abs().mean()),
                    positive=int((t>bound).sum()),negative=int((t< -bound).sum()))
    assert (diff.abs()<=travel+1.e-9).all()
    return dict(n=x.shape[1],first=describe(x[0]),last=describe(x[-1]),
                positive=int((diff>0).sum()),negative=int((diff<0).sum()),
                outward=int((x[-1].abs()>x[0].abs()).sum()),inward=int((x[-1].abs()<x[0].abs()).sum()),
                change=float(diff.mean()),mean_abs_change=float(diff.abs().mean()),
                travel=float(travel.mean()),net_over_travel=float(diff.abs().sum())/path if path else None,
                adjacent_nonzero=int((events!=0).sum()),reverse=int((events<0).sum()),
                all_same=int(((events>0).all(0)&moving).sum()),all_nonzero=int(moving.sum()))


def changes(mu,sigma):
    """Break the mean term down separately for each of eight action channels."""
    assert mu.ndim==3 and mu.shape[-1]==8 and mu.shape[0]==26 and mu.shape[1]>0
    assert sigma.shape==(len(mu),8) and (sigma>0).all()
    assert torch.isfinite(mu).all() and torch.isfinite(sigma).all()
    m=(mu[1:]-mu[:-1]).square().mean(1)
    actual=.5*m/sigma[1:].square()
    fixed=.5*m/sigma[0].square()
    def window(lo,hi):
        return dict(at=54000+200*hi,actual=actual[lo:hi].mean(0).tolist(),
                    fixed=fixed[lo:hi].mean(0).tolist(),rms=m[lo:hi].mean(0).sqrt().tolist(),
                    std=sigma[hi].tolist(),wrist=wrist(mu[lo:hi+1,:,6],float(limits('cpu',.9)[6])))
    return dict(initial_std=sigma[0].tolist(),windows=[window(i,i+5) for i in range(0,25,5)],
                all_steps=window(0,25))


def run(root,mode):
    torch.manual_seed(75156)
    special=mode=='adaptive_segment'
    name=Path('adaptiveSpacing58.json' if special else 'updateSpacing56.json')
    previous=json.loads(name.read_bytes())
    obs,groups,sources=inputs(root,BASE)
    assert previous['sources']==sources
    net=network(obs)
    reports={}
    for key,model in previous['models'].items():
        s='AdaptiveS68U5000' if special else NAMES[key]
        train=Path(s+'.json')
        log=train.with_suffix('.log')
        assert digest(train)==model['training'] and digest(log)==json.loads(train.read_bytes())['log']
        source={'plain':'ordinary','fixed':'mean','fresh':'mean','adaptive':'official'}[key]
        initial,sha,_=locate('original',source)
        assert sha==model['initial']
        out=[inference(net,obs,load(initial)['actor_state_dict'])]
        for i,point in enumerate(model['snapshots']):
            assert point['at']==54200+200*i
            path=verified(log,point['at'],offset=1000)
            assert digest(path)==point['sha']
            out.append(inference(net,obs,load(path)['actor_state_dict']))
        mu,std=[torch.stack(v) for v in zip(*out,strict=True)]
        result={}
        for group,n in previous['n'].items():
            g=groups[group]
            assert int(g.sum())==n
            r=changes(mu[:,g],std)
            for point,old in zip(r['windows'],model['windows'],strict=True):
                assert point['at']==old['at']
                q=old['shift'][group]
                assert abs(point['actual'][6]-q['mean_j7'])<1.e-9
                assert abs(sum(point['fixed'])-q['at_54k_scales'])<1.e-9
                assert abs(sum(point['actual'])-q['mean_term'])<1.e-9
            result[group]=r
        reports[key]=result
    return dict(spacing=digest(name),sources=sources,wrist_bound=float(limits('cpu',.9)[6]),
                interval_updates=200,scale_reference=54000,models=reports)


if __name__=='__main__':
    torch.set_num_threads(4)
    assert len(sys.argv)==3 and sys.argv[2] in ('ordinary_segment','adaptive_segment')
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,indent=2))

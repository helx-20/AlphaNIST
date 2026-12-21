"""Project two reset allocations using fixed catalogs and ordinary frozen starts."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from adaptive_reset import high_risk
from matched import sha
from rolling_rank import SCORES
from state_risk import load
from target_calibration_report import check,repeat_check
from target_reset import probabilities


def designs(cells,high):
    task=cells%5
    p,standard=probabilities(cells,high)
    # Convert the task-normalized top slots to a joint law. The original
    # mixture assigns 1/2 of the mass to this law and 1/2 to p.
    focus=2*standard-p
    mask=high>0
    for name,alpha in [('20',1/9),('55',.5)]:
        q=(1-alpha)*p+alpha*focus
        if name=='55':
            torch.testing.assert_close(q,standard,rtol=0,atol=1e-14)
        assert (q>=.5*p).all()
        torch.testing.assert_close(torch.bincount(task,weights=q),torch.full((5,),.2,dtype=q.dtype),
                                   rtol=0,atol=1e-12)
        yield name,q/p,dict(mix=alpha,high_mass_p=float(p[mask].sum()),high_mass_q=float(q[mask].sum()),
                            min_weight=float((p/q).min()),max_weight=float((p/q).max()),
                            reset_relative_ess=float(1/(p.square()/q).sum()))


def by_failure(slots,failed,values):
    """Descriptive conditional means. Resample whole slots with a failure."""
    codes,inv=np.unique(slots[failed],return_inverse=True)
    assert len(codes)>0
    counts=np.bincount(inv)
    rng=np.random.default_rng(43173)
    ix=rng.integers(0,len(codes),size=(5000,len(codes)))
    totals=counts[ix].sum(1)
    out={}
    for name,x in values.items():
        v=x[failed]
        assert np.isfinite(v).all()
        draws=np.bincount(inv,weights=v)[ix].sum(1)/totals
        out[name]=dict(mean=float(v.mean()),interval=np.percentile(draws,[2.5,97.5]).tolist())
    return out


def project(cells,slots,age,unsafe,timeout,highs):
    assert torch.equal(unsafe&timeout,torch.zeros_like(unsafe)) and (age>0).all()
    assert len(age)==len(unsafe)==len(slots)
    assert tuple(highs)==SCORES
    task=cells[slots]%5
    assert (torch.bincount(task)*5==len(slots)).all()
    flags=dict(safety=unsafe,timeout=timeout,any=unsafe|timeout)
    result=dict(starts=len(slots),mean_duration=float(age.double().mean()),models={},
                observed={k:int(y.sum()) for k,y in flags.items()})
    hits={}
    for model,hi in highs.items():
        hit=hi[slots]>0
        hits[model]=hit
        chosen=dict(n=int(hit.sum()),slots=int((hi>0).sum()),by_task=[])
        for t in range(5):
            within=task==t
            chosen['by_task'].append(dict(starts=int((within&hit).sum()),
                         safety=int((within&unsafe).sum()),high_safety=int((within&unsafe&hit).sum())))
        for cause,y in flags.items():
            chosen[cause]=dict(hits=int((hit&y).sum()),unique_slots=int(slots[hit&y].unique().numel()),
                               fraction=float(hit[y].double().mean()) if y.any() else None)
        proposals={}
        for key,mult,meta in designs(cells,hi):
            m=mult[slots].numpy()
            # A fixed number of episode starts under q has expected duration
            # E_p[(q/p)L]. Divide projected raw counts by this cost multiplier.
            cost=float(m@age.numpy()/age.sum().item())
            row=dict(**meta,empirical_mean_ratio=float(m.mean()),cost_ratio=cost)
            for cause,y in flags.items():
                if not y.any():
                    row[cause]=None
                    continue
                stats=by_failure(slots.numpy(),y.numpy(),dict(raw_ratio=m,second_ratio=1/m))
                stats['raw_per_step_ratio']=stats['raw_ratio']['mean']/cost
                # Independent complete starts only. Compare the variance of
                # the unnormalized importance estimate of E_p[Y] at equal
                # expected steps, using Var_q(wY)=mu*R-mu**2.
                mu=float(y.double().mean())
                second=stats['second_ratio']['mean']
                stats['cost_times_second_ratio']=cost*second
                stats['iid_variance_ratio_at_equal_cost']=cost*(second-mu)/(1-mu) if mu<1 else None
                row[cause]=stats
            proposals[key]=row
        result['models'][model]=dict(high=chosen,proposals=proposals)
    gaps={b+'_minus_'+a:100.*(hits[b].int()-hits[a].int()).double().numpy()
          for a,b in [('binary','safety'),('safety','equal'),('binary','equal')]}
    result['safety_recall_change_pp']=by_failure(slots.numpy(),unsafe.numpy(),gaps)
    return result


def ordinary(arm):
    assert arm['mode']=='control'
    check(arm)
    x=arm['observations']
    rows=x[x[:,0]<len(arm['issued'])]
    rows=rows[arm['wanted'][rows[:,0].long()]]
    _,slot,age,w,fail,bad=rows.T
    assert (w==1).all() and (fail>=bad).all() and len(rows)==5*arm['cfg']['per_task']
    assert torch.equal(torch.sort(rows[:,0].long()).values,torch.where(arm['wanted'])[0])
    return slot.long(),age.long(),bad.bool(),(fail>bad)


def run(folder,repeat=True):
    rank=folder/'rank53/rank.pt'
    a=load(rank)
    cells=a['cells']
    cfg=a['cfg']
    cat=a['catalog']
    assert tuple(cat['high'])==tuple(cat['scores'])==SCORES
    for name,file in zip(SCORES,('StableScale20','StableCause20','StableEqual20'),strict=True):
        assert cfg['score_sha'][name]==sha(folder.parent/'rollouts'/(file+'.pt'))
        _,hi=high_risk(cells,cat['scores'][name])
        torch.testing.assert_close(hi,cat['high'][name],rtol=1e-6,atol=1e-9)
    control=folder/'calibration53/control.pt'
    base=load(control)
    assert torch.equal(a['tape'][:len(base['issued'])],base['issued'])
    assert torch.equal(cells,base['cells']) and torch.equal(a['wanted'],base['wanted'])
    for key in ('tasks','sha','reference_panel','classifier','seed','draw_seed'):
        assert base['cfg'][key]==cfg[key]
    delta=(base['high']>0)^(cat['high']['binary']>0)
    result=dict(rank_sha=sha(rank),score_sha=cfg['score_sha'],tasks=cfg['tasks'],
                binary_support_mismatches=int(delta.sum()),arms={})
    for name in (('calibration53','calibrationRepeat53') if repeat else ('calibration53',)):
        path=folder/name/'control.pt'
        arm=load(path)
        if name!='calibration53':
            repeat_check(base,arm,sha(control))
        projection=project(cells,*ordinary(arm),cat['high'])
        result['arms'][name]=dict(control_sha=sha(path),draw_seed=arm['cfg']['draw_seed'],**projection)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    if len(sys.argv) not in (2,3) or len(sys.argv)==3 and sys.argv[2]!='--first':
        sys.exit('reset_projection.py BALANCED20 [--first]')
    print(json.dumps(run(Path(sys.argv[1]),len(sys.argv)==2),allow_nan=False,indent=2))

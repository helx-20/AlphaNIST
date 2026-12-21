"""Compare two ranking scores on the same frozen, unbranched diagnostic paths.

Rank within each task and age for a cross-sectional top decile. For a timing
diagnostic, use fixed thresholds from an independent validation catalog and
average all offsets of a periodic check. Neither replays a branching policy.
"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from adaptive_reset import high_risk
from cause_risk import network
from five import TASKS
from risk_tail import tail_draws,compare_rates
from state_risk import load,digest,Risk,auc
from trigger_clock import score,phase_counts,metrics

MESH=(6,14,13,8,19)
ARMS=('binary','safety')


def episode_auc(length,safety,prob):
    """Compare a random step of a random safety episode to one of a random other episode."""
    assert len(length)==len(safety) and (length>0).all() and len(prob)==length.sum()
    assert np.isfinite(prob).all() and 0<safety.sum()<len(safety)
    y=np.repeat(safety,length)
    w=np.repeat(1./length,length)
    _,idx=np.unique(prob,return_inverse=True)
    mass=np.bincount(idx,weights=w*y)
    rest=np.bincount(idx,weights=w*(~y))
    np.testing.assert_allclose([mass.sum(),rest.sum()],[safety.sum(),(~safety).sum()])
    return float(mass@(np.cumsum(rest)-.5*rest)/(mass.sum()*rest.sum()))


def top(task,score_,unsafe,failed):
    assert (failed>=unsafe).all() and len(task)==len(score_)==len(unsafe)==len(failed)
    tasks,high=high_risk(torch.tensor(task),torch.tensor(score_,dtype=torch.double))
    sizes=torch.bincount(tasks)[tasks]
    k=(sizes.double()*.1).round().clamp_min(1)
    take=(k*high).numpy()
    assert abs(take.sum()-sum(max(1,round(.1*(task==t).sum())) for t in range(5)))<1e-7
    row=dict(n=len(task),selected=float(take.sum()))
    for name,y in [('safety',unsafe),('timeout',failed&~unsafe),('any',failed)]:
        mass=float(take@y)
        row[name]=dict(total=int(y.sum()),captured=mass,precision=float(mass/take.sum()),
                       recall=mass/int(y.sum()) if y.any() else None)
    return row


def snapshot(d,age,reps,arms=ARMS):
    mask=d['age']==age
    episode=np.flatnonzero(d['length']>age)
    task=d['mesh'][mask]
    assert np.array_equal(task,d['task'][episode])
    slot,unsafe,failed=[d[k][episode] for k in ('slot','safety','fail')]
    values=d['prob'][:,mask]
    ids=np.full(len(task),-1,dtype=np.int64)
    rows={}
    samples=[]
    for j,(name,m) in enumerate(zip(TASKS,MESH,strict=True)):
        use=task==m
        assert use.any()
        ids[use]=j
        draws=np.stack([tail_draws(slot[use],s[use],unsafe[use],731+j,reps) for s in values])
        samples.append(draws)
        rows[name]=dict(n=int(use.sum()),safety=int(unsafe[use].sum()),**compare_rates(*draws))
    assert ids.min()>=0
    out=dict(tasks=rows,macro_precision=compare_rates(*np.mean(samples,axis=0)))
    for arm,s in zip(arms,values,strict=True):
        row=top(ids,s,unsafe,failed)
        row['safety_auc']=auc(torch.tensor(unsafe).long(),torch.tensor(s))
        assert np.isclose(row['safety']['captured'],
                          sum(r['old' if arm==arms[0] else 'new']*max(1,round(r['n']*.1))
                              for r in rows.values()))
        out[arm]=row
    return out


def phase_change(slots,a,b,period):
    """Paired changes conditional on validation thresholds, clustered by safety slot."""
    keys=('high5','high10','high20','first5','selected')
    delta=np.stack([(b[k]-a[k]) for k in keys],axis=1)/period
    unique,idx=np.unique(slots,return_inverse=True)
    assert len(idx)==len(delta) and len(unique)>0
    sums=np.stack([np.bincount(idx,weights=x) for x in delta.T],1)
    n=np.bincount(idx)
    draw=np.random.default_rng(53420).integers(0,len(n),(5000,len(n)))
    changes=sums[draw].sum(1)/n[draw].sum(1)[:,None]
    return {key:dict(pp=float(100*delta[:,j].mean()),
                     interval_pp=np.percentile(changes[:,j]*100,[2.5,97.5]).tolist())
            for j,key in enumerate(keys)}


def timing(valid,diag,arms=ARMS):
    out={}
    unsafe=diag['safety']
    pairs={p:[] for p in (32,8,1)}
    for j,name in enumerate(arms):
        high=np.zeros_like(diag['age'],dtype=bool)
        low=np.zeros_like(high)
        bounds={}
        for task,mid in zip(TASKS,MESH,strict=True):
            val=valid['prob'][j][(valid['age']>0)&(valid['mesh']==mid)]
            use=(diag['age']>0)&(diag['mesh']==mid)
            lo,hi=np.quantile(val,[.2,.9])
            assert lo<hi and use.any()
            high[use]=diag['prob'][j,use]>=hi
            low[use]=diag['prob'][j,use]<=lo
            bounds[task]=dict(low=float(lo),high=float(hi),active=int(use.sum()),
                              above=int(high[use].sum()),below=int(low[use].sum()))
        out[name]=dict(cutoffs=bounds)
        for period in pairs:
            c=phase_counts(diag['length'],high,low,period)
            pairs[period].append({k:v[unsafe] for k,v in c.items()})
            row=metrics(diag['fail'],unsafe,c,period)
            row['safety_last5_counts']={k:int(c[k][unsafe].sum()) for k in ('eligible5','high5','first5')}
            out[name][period]=row
    out['paired_safety_change']={p:phase_change(diag['slot'][unsafe],*pair,p)
                                 for p,pair in pairs.items()}
    return out


@torch.no_grad()
def run(prefix,cause,reps=5000,reference_cause=None):
    torch.set_num_threads(4)
    source=prefix.with_suffix('.pt')
    old=load(source)
    ref=old['summary']
    meta=load(cause)['summary']
    assert digest(source)==meta['source']=='230fee1ad8efe25aafde77d7bcb50c07a7315bf86fe306480ab128cb5082b2f6'
    if reference_cause is None:
        assert 'sampling' not in meta
        binary=Risk()
        binary.load_state_dict(old['model'])
        before=binary.eval()
        arms=ARMS
        ref_sha=digest(source)
    else:
        before=network(reference_cause,ref)
        prev=load(reference_cause)['summary']
        assert 'sampling' not in prev and prev['labels']==meta['labels'] and prev['source']==meta['source']
        assert meta['sampling']['steps_per_epoch']==[63*n for n in meta['labels']['train']['episodes']]
        arms=('all_steps','equal_steps')
        ref_sha=digest(reference_cause)
    nets=[before,network(cause,ref)]
    valid,diag=[score(prefix.with_name(ref['records'][i]['folder']),ref,nets,i) for i in (1,2)]
    unsafe=diag['safety']
    assert valid['bank']!=diag['bank'] and unsafe.sum()==249 and diag['fail'].sum()==305
    label=torch.tensor(np.repeat(unsafe,diag['length'])).long()
    result=dict(policy=ref['sha'],valid=valid['bank'],diag=diag['bank'],
                classifiers={arms[0]:ref_sha,arms[1]:digest(cause)},reps=reps,
                episode_safety_auc={k:episode_auc(diag['length'],unsafe,s)
                  for k,s in zip(arms,diag['prob'],strict=True)},
                safety_slots=len(np.unique(diag['slot'][unsafe])),safety_steps=int(label.sum()),
                all_steps=len(label),all_safety_auc={k:auc(label,torch.tensor(s))
                  for k,s in zip(arms,diag['prob'],strict=True)},timing=timing(valid,diag,arms),
                ages={k:snapshot(diag,k,reps,arms) for k in (0,20,32,40,64)})
    for age,key in [(0,'start'),(20,'step20'),(40,'step40')]:
        assert result['ages'][age][arms[1]]['safety_auc']==meta['diagnostic']['safety'][key]['auc']
    assert result['all_safety_auc'][arms[1]]==meta['diagnostic']['safety']['all']['auc']
    if reference_cause is not None:
        for age,key in [(0,'start'),(20,'step20'),(40,'step40')]:
            assert result['ages'][age][arms[0]]['safety_auc']==prev['diagnostic']['safety'][key]['auc']
        assert result['all_safety_auc'][arms[0]]==prev['diagnostic']['safety']['all']['auc']
    assert all(x['n']==4096 for x in result['ages'][0]['tasks'].values())
    return result


if __name__=='__main__':
    if len(sys.argv) not in (4,5):
        sys.exit('cause_diagnostic.py BINARY_PREFIX NEW_MODEL.pt RESULT.json [PRIOR_CAUSE.pt]')
    out=run(Path(sys.argv[1]),Path(sys.argv[2]),reference_cause=Path(sys.argv[4]) if len(sys.argv)==5 else None)
    with Path(sys.argv[3]).open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
    print('CAUSE_DIAG_OK',out['all_safety_auc'],flush=True)

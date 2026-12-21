"""Offline timing diagnostic on the frozen, capped, independent rollout bank.

Use fixed cutoffs from the separate validation catalog. Average over every
possible alignment between episode start and rollout boundary. Only the
unmodified source trajectories are available here.
"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from five import TASKS
from state_risk import load, digest, Risk, read, predict


def score(folder, summary, nets, bank):
    meta=json.loads((folder/'index.json').read_text())
    assert meta['bank']==summary['banks'][bank]==digest(folder/'bank.pt')
    assert all(not x['excluded'] for x in meta['trials'])
    lengths=np.concatenate([x['length'] for x in meta['trials']])
    slots=np.concatenate([x['slots'] for x in meta['trials']])
    x,y,t,m,_=read(folder,summary['sha'])
    predictions=np.stack([predict(net,x).softmax(1)[:,1].numpy() for net in nets])
    action=np.flatnonzero(t.numpy()==0)
    assert np.array_equal(action,np.cumsum(lengths)-lengths)
    assert len(slots)==len(lengths)==20480 and np.isfinite(predictions).all()
    task=m.numpy()[action]
    label=y.numpy()[action].astype(bool)
    flags=np.concatenate([r['outcome'] for r in meta['trials']]).astype(bool)
    safety=flags[:,:3].any(1)
    assert np.array_equal(label,safety | ~flags[:,3])
    assert np.all(flags[label & ~safety,4])
    assert np.array_equal(np.repeat(task,lengths),m.numpy())
    assert np.array_equal(np.repeat(label,lengths),y.numpy())
    return dict(prob=predictions,mesh=m.numpy(),age=t.numpy(),length=lengths,task=task,
                slot=slots,fail=label,safety=safety,bank=meta['bank'])


def phase_counts(length, high, low, period):
    """Count start phases. A prior low assignment also removes a lane from the unit pool."""
    n=len(length)
    ids=np.repeat(np.arange(n),length)
    age=np.arange(len(ids))-(np.cumsum(length)-length)[ids]
    assert not (high & low).any() and len(ids)==len(high)==len(low)
    valid=age>0
    high=high & valid
    low=low & valid
    key=ids*period+age%period
    first=np.full(n*period,len(ids),dtype=np.int64)
    event=high|low
    np.minimum.at(first,key[event],np.flatnonzero(event))
    first=first.reshape(n,period)
    chose=np.r_[high,False][first]
    removed=np.r_[low,False][first]
    left=length[ids]-age
    remaining=np.r_[left,0][first]
    out=dict(selected=chose.sum(1),removed=removed.sum(1),steps=(remaining*chose).sum(1))
    for k in (5,10,20):
        mask=high & (left<=k)
        hits=np.zeros(n*period,dtype=bool)
        hits[key[mask]]=True
        out[f'eligible{k}']=np.minimum(np.minimum(length-1,k),period)
        out[f'high{k}']=hits.reshape(n,period).sum(1)
        out[f'first{k}']=(chose & (remaining<=k)).sum(1)
        assert (out[f'first{k}']<=out[f'high{k}']).all()
        assert (out[f'high{k}']<=out[f'eligible{k}']).all()
    assert (out['selected']+out['removed']<=period).all()
    return out


def metrics(fail, safety, counts, period):
    n=len(fail)*period
    nf=int(fail.sum())*period
    selected=int(counts['selected'].sum())
    good=int(counts['selected'][fail].sum())
    steps=int(counts['steps'].sum())
    assert 0<good<=selected<=n
    out=dict(episode_phases=n,failure_phases=nf,chosen=selected,chosen_failed=good,
             removed_by_low=int(counts['removed'].sum()),selected_steps=steps,
             frac_selected=selected/n,precision=good/selected,recall=good/nf,
             mean_remaining=steps/selected,suffix10k=1e4*good/steps)
    for name,use in [('safety',safety),('timeout',fail & ~safety)]:
        total=int(use.sum())*period
        sel=int(counts['selected'][use].sum())
        out[name]=dict(failure_phases=total,chosen_failed=sel,precision=sel/selected,
                       recall=sel/total,suffix10k=1e4*sel/steps,
                       mean_remaining=float(counts['steps'][use].sum()/sel) if sel else None)
        for k in (5,10,20):
            out[name][k]={key:int(counts[f'{key}{k}'][use].sum())/total for key in ('eligible','high','first')}
    assert out['safety']['chosen_failed']+out['timeout']['chosen_failed']==good
    for k in (5,10,20):
        out[k]={name:int(counts[f'{name}{k}'][fail].sum())/nf for name in ('eligible','high','first')}
    return out


def paired(diag, a,b,period):
    """Condition on fitted thresholds. Resample original failure slots jointly."""
    failed=diag['fail']
    slots=diag['slot'][failed]
    labels=['selected','first5','first10','first20']
    deltas=np.stack([(b[k]-a[k])[failed] for k in labels],1)/period
    u,index=np.unique(slots,return_inverse=True)
    sums=np.stack([np.bincount(index,weights=v) for v in deltas.T],1)
    freq=np.bincount(index)
    rng=np.random.default_rng(53420)
    pick=rng.integers(0,len(u),size=(5000,len(u)))
    draws=sums[pick].sum(1)/freq[pick].sum(1)[:,None]
    return {k:dict(pp=float(100*deltas[:,j].mean()),
                   interval_pp=np.percentile(draws[:,j]*100,[2.5,97.5]).tolist())
            for j,k in enumerate(labels)}


@torch.no_grad()
def run(prefixes):
    torch.set_num_threads(3)
    models=[load(p.with_suffix('.pt')) for p in prefixes]
    summaries=[m['summary'] for m in models]
    a,b=summaries
    assert a['sha']==b['sha'] and a['banks']==b['banks'][:len(a['banks'])]
    nets=[]
    for m in models:
        net=Risk()
        net.load_state_dict(m['model'])
        nets.append(net.eval())
    def bank(suffix,i):
        return score(prefixes[0].with_name(prefixes[0].name+'-'+suffix),a,nets,i)
    valid=bank('valid',1)
    diag=bank('diag',2)
    assert valid['bank']!=diag['bank'] and diag['fail'].sum()==305
    info=dict(policy=a['sha'],valid=valid['bank'],diag=diag['bank'],
              classifiers=[digest(p.with_suffix('.pt')) for p in prefixes],
              diagnostic_episodes=len(diag['fail']),diagnostic_failures=int(diag['fail'].sum()),
              diagnostic_failure_slots=int(len(np.unique(diag['slot'][diag['fail']]))),
              rates={})
    for fraction in (.1,.01):
        outcomes={}
        cache={p:[] for p in (32,8,1)}
        for j,prefix in enumerate(prefixes):
            high=np.zeros_like(diag['age'],dtype=bool)
            low=np.zeros_like(high)
            limits={}
            for name,mid in zip(TASKS,(6,14,13,8,19),strict=True):
                val=valid['prob'][j][(valid['age']>0)&(valid['mesh']==mid)]
                mask=(diag['age']>0)&(diag['mesh']==mid)
                lo,hi=np.quantile(val,[2*fraction,1-fraction])
                assert lo<hi and mask.any()
                high[mask]=diag['prob'][j,mask]>=hi
                low[mask]=diag['prob'][j,mask]<=lo
                limits[name]=dict(low=float(lo),high=float(hi),active=int(mask.sum()),
                                  above=int(high[mask].sum()),below=int(low[mask].sum()))
            arm=dict(cutoffs=limits)
            for period in cache:
                counts=phase_counts(diag['length'],high,low,period)
                arm[period]=metrics(diag['fail'],diag['safety'],counts,period)
                cache[period].append(counts)
            outcomes[prefix.name]=arm
        outcomes['paired_change']={p:paired(diag,*pair,p) for p,pair in cache.items()}
        info['rates'][fraction]=outcomes
    return info


if __name__=='__main__':
    result=run([Path(p) for p in sys.argv[1:3]])
    with Path(sys.argv[3]).open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)

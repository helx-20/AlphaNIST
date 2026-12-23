"""Check initial ranking prospectively on the first thousand updates, before any refresh."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pool_catalog import SIZE,WIDTH,SEEDS,location
from refresh_fit import signature
from search_trial import SAFETY
from state_risk import digest,load
from fixed_five import TASKS
from pool_evidence import inputs,starts,births
from pool_publish import BANK,REFERENCE,CLASSIFIER,OFFICIAL,source,trace


def top(score,p,cut):
    """Fix the threshold by target mass on the entire catalog, never by observed counts."""
    assert len(score)==len(p) and 0<cut<1 and np.isfinite(score).all() and (p>0).all()
    assert abs(p.sum()-1)<1.e-10
    order=np.argsort(-score,kind='stable')
    keep=np.zeros_like(p)
    x=p[order]
    keep[order]=np.clip((cut-np.r_[0.,x.cumsum()[:-1]])/x,0,1)
    assert abs(keep@p-cut)<1.e-10
    return keep


def labels(rec,bill,rank,width=WIDTH):
    """Reconstruct all starts with a complete horizon, including every clean success."""
    assert rec['mode']=='control' and rec['ticks']==bill['ticks'] and bill['n']==width
    resets=rec['draw_summary']['resets'].numpy().astype(np.int64)
    root,slot=resets.T
    rows=bill['rows'].numpy()
    assert np.array_equal(rows[:,0].astype(np.int64)%width,rows[:,1].astype(np.int64)%width)
    assert len(np.unique(root))==len(root)
    keep=(root//width<=rec['ticks']-350)
    assert keep.any()
    # Associate each natural terminal with its very next reset on that lane.
    order=np.lexsort((root//width,root%width))
    sequence=root[order]
    ix=np.flatnonzero(np.diff(sequence%width)==0)
    left,right=sequence[ix],sequence[ix+1]
    assert ((right-left>=width)&(right-left<=width*350)).all()
    assert (rec['ticks']-(sequence[np.r_[np.diff(sequence%width)!=0,True]]//width)<350).all()
    assert not np.isin(root[keep],sequence[np.r_[np.diff(sequence%width)!=0,True]]).any()
    ends=rows[:,0].astype(np.int64)+width
    reverse=np.argsort(right)
    j=reverse[np.searchsorted(right[reverse],ends)]
    assert np.array_equal(right[j],ends) and np.array_equal(left[j],rows[:,1])
    assert np.array_equal(slot[order[ix[j]]],rows[:,2])
    cls=np.zeros(len(root),dtype=np.int8)
    cls[order[ix[j]]]=2-rows[:,3].astype(np.int8)
    clock=(root//width)*2*width+rank*width+root%width
    return clock[keep],slot[keep],cls[keep]


def counts(rows,p,q):
    clock,slot,cls=(np.concatenate(v) for v in zip(*rows,strict=True))
    assert len(np.unique(clock))==len(clock) and np.isin(cls,[0,1,2]).all()
    assert (slot>=0).all() and slot.max()<len(p)
    first=np.lexsort((clock,slot))
    first=first[np.r_[True,np.diff(slot[first])!=0]]
    def histogram(i,weight):
        target=np.bincount(3*slot[i]+cls[i],weights=weight[slot[i]],minlength=3*len(p))
        return target.reshape(-1,3)
    return (histogram(slice(None),p/q),histogram(first,p),
            dict(complete=len(slot),failed=int((cls>0).sum()),first=len(first),
                 first_failed=int((cls[first]>0).sum()),unseen_mass=float(1-p[slot[first]].sum())))


def metrics(hist,score,p):
    mass=hist.sum(1)
    failed=hist[:,1:].sum(1)
    assert hist.shape==(len(p),3) and failed.sum()>0
    out=dict(brier=float(((score**2)@hist[:,0]+(1-score)**2@failed)/mass.sum()),
             predicted=float(score@mass/mass.sum()),observed=float(failed.sum()/mass.sum()),top={})
    for cut in (.01,.10):
        z=top(score,p,cut)
        safety,timeout=z@hist[:,1:]
        row=dict(nonzero=int((z>0).sum()),target=float(z@p),mass_share=float(z@mass/mass.sum()),
                 coverage=float(z@failed/failed.sum()),safety=float(safety),timeout=float(timeout),
                 rate=float(z@failed/(z@mass)) if z@mass else None)
        out['top'][str(cut)]=row
    return out


def predictions(root,name,iteration):
    """The old risk model is prospective. Later models reuse these slots and are descriptive."""
    if not iteration:
        assert name=='original'
        path=root/'rollouts'/'StableEqual20.pt'
        assert digest(path)==SAFETY and signature(load(path)['model'])==CLASSIFIER
        return dict(classifier=CLASSIFIER,model=SAFETY,fit='pre-existing'),inputs(root)[1]
    assert name in ('flowplain','flowtree') and iteration in (1,2)
    from flow_hook import rescore
    tag=f'Search{name.capitalize()}S66U5000'
    logs=Path(tag+'.log').read_text().splitlines()
    folder=root/'target20'/'search'/tag
    tick=64000*iteration
    path=folder/f'risk-{tick}.pt'
    proof=load(path)
    fit=proof['summary']
    current=signature(proof['model'])
    assert current==fit['current'] and fit['reference']==REFERENCE and fit['at']==tick
    previous=CLASSIFIER if iteration==1 else signature(load(folder/'risk-64000.pt')['model'])
    assert fit['previous']==previous
    for k in (0,1):
        assert sum(s.startswith(f'FLOW_READY {k} {tick} {current} {digest(path)} ') for s in logs
                   if s.startswith('FLOW_READY '))==1
    risk=rescore(proof['model'],location(root),REFERENCE)
    assert torch.equal(risk,proof['scores'])
    return dict(classifier=current,model=digest(path),fit=name,at=tick,retrospective=True),risk.numpy()


def stream(path,seed,ticks,ref):
    tasks,_,p,q=ref
    part=load(path)
    assert part['seed']==seed and part['bank']==BANK and part['ticks']==ticks
    draws=part['draws']
    at,slot,_=starts(draws,seed,ticks,tasks,p,q)
    failed=part['failures']
    assert failed.dtype==torch.float64 and failed.ndim==2 and failed.shape[1]==7
    x=failed.numpy()
    assert np.isfinite(x).all() and x.min()>=0 and x[:,5].min()>0
    assert np.array_equal(x[:,:4],x[:,:4].astype(np.int64))
    end,root,index,safe=x[:,:4].astype(np.int64).T
    assert np.all(np.diff(end)>0) and end[-1]<ticks*WIDTH and safe.max()<=1
    assert len(np.unique(root))==len(root) and (end>=root).all()
    assert np.array_equal(x[:,4],(p[index]/q[index]).astype(np.float32))
    assert np.all((end-root)[safe==0]==349*WIDTH)
    births(at,slot,root,index)
    # All starts close naturally in this arm. A completed path is immediately followed by a reset.
    assert len(at)>WIDTH
    sample=labels(dict(mode='control',ticks=ticks,draw_summary=draws),
                  dict(n=WIDTH,ticks=ticks,rows=failed),SEEDS.index(seed))
    order=np.lexsort((at//WIDTH,at%WIDTH))
    keep=np.diff(at[order]%WIDTH)==0
    finished=slot[order[:-1][keep]]
    totals=np.stack([np.bincount(tasks[v],minlength=5) for v in (finished,index,index[safe==1])],1)
    assert totals[:,0].sum()==len(at)-WIDTH and totals[:,1].sum()==len(root)
    return sample,totals,dict(seed=seed,sha=digest(path),starts=len(at),completed=len(finished),
                              failed=len(end),eligible=len(sample[0]),failed_eligible=int((sample[2]>0).sum()))


def detail(hist,score,p,tasks):
    overall=metrics(hist,score,p)
    overall['ratio']=overall['predicted']/overall['observed']
    overall['by_task']={}
    top1=top(score,p,.01)
    all_failed=hist[:,1:].sum()
    for k,name in enumerate(TASKS):
        selected=tasks==k
        h=hist[selected]
        base=p[selected]
        mass=h.sum(1)
        bad=h[:,1:].sum(1)
        assert bad.sum()>0
        predicted=score[selected]@mass/mass.sum()
        observed=bad.sum()/mass.sum()
        within=top(score[selected],base/base.sum(),.10)
        z=top1[selected]
        overall['by_task'][name]=dict(predicted=predicted,observed=observed,ratio=predicted/observed,
                                      share_of_failures=bad.sum()/all_failed,
                                      within_top10_coverage=within@bad/bad.sum(),
                                      within_top10_rate=within@bad/(within@mass) if within@mass else None,
                                      global_top1_target=z@base,global_top1_captured=z@bad/all_failed)
    assert abs(sum(v['global_top1_captured'] for v in overall['by_task'].values())-overall['top']['0.01']['coverage'])<1.e-10
    return overall


@torch.no_grad()
def run(root,budget=5000,refresh=0):
    assert budget in (36,5000) and refresh in (0,1,2)
    age=54036 if budget==36 else 55000
    assert not refresh or budget==5000
    ticks=(age-54000)*32
    raw,model=source('poolplain',age)
    proof=trace(raw,'poolplain',age)
    assert proof['parent']==OFFICIAL and proof['ticks']==ticks
    folder=root/'target20'/'search'/proof['stem']
    ref=inputs(root)
    tasks,risk,p,q=ref
    paths=[folder/f'first-block-{s}.pt' for s in SEEDS]
    rows,counts_by_worker,files=zip(*(stream(f,s,ticks,ref) for f,s in zip(paths,SEEDS,strict=True)),strict=True)
    count=np.sum(counts_by_worker,axis=0)
    if budget==5000:
        _,d,c,s,_=np.array(proof['training']).T
        assert np.array_equal(count,np.stack((d,d-c,s),1))
    else:
        pilot=json.loads(Path(proof['stem']+'.json').read_bytes())
        assert pilot['model']['sha']==digest(model)
        assert np.array_equal(count,np.array(pilot['total']['by_task'])[:,1:])
    from global_audit import reference
    from pool_catalog import check
    original,rebuilt=reference(root,check(root,BANK))
    assert np.array_equal(risk,rebuilt) and original['sha']==REFERENCE
    per_episode,first,info=counts(rows,p,q)
    assert abs(first.sum()+info['unseen_mass']-1)<1.e-10
    assert info['complete']==sum(r['eligible'] for r in files)
    assert info['failed']==sum(r['failed_eligible'] for r in files)
    reports=[]
    for name,k in [('original',0)]+[(m,i) for i in range(1,refresh+1) for m in ('flowplain','flowtree')]:
        stamp,score=predictions(root,name,k)
        if not k:
            assert np.array_equal(risk,score)
        reports.append(dict(**stamp,per_episode=detail(per_episode,score,p,tasks),
                            first_per_slot=detail(first,score,p,tasks)))
    return dict(arm=proof['stem'],parent=OFFICIAL,policy=digest(model),log=proof['log'],files=files,
                catalog=BANK,inputs=original['inputs'],reference=REFERENCE,through=age,
                final_start=ticks-350,totals=info,models=reports)


if __name__=='__main__':
    assert len(sys.argv)==4
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),allow_nan=False,indent=2))

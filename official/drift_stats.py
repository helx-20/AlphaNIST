"""Describe additional replays. Each reset, slot or time block enters as a whole."""
import numpy as np
from drift_plan import RULES,LANES,COPIES,ROUNDS

PAIRS=((1,0),(2,0),(3,0),(3,2),(3,1),(5,4),(6,4))
METRICS=('safety','within5','timeout')


def grouped(rows,cluster,values):
    labels,ix=np.unique(cluster,return_inverse=True)
    n=len(RULES)
    assert rows.shape[0]==len(cluster)==len(values)
    bins=ix*n+rows[:,0]
    return np.stack([np.bincount(bins,weights=col,minlength=n*len(labels))
                     for col in values.T],1).reshape(len(labels),n,-1)


def compare(totals):
    """Column order: trials, steps, unsafe, unsafe within five actions."""
    assert totals.ndim==3 and totals.shape[1:]==(len(RULES),4)
    result={}
    for a,b in PAIRS:
        pair=f'{RULES[a]}_over_{RULES[b]}'
        result[pair]={}
        for k,f in enumerate(METRICS[:2],2):
            for j,den in enumerate(('per_rollout','per_step')):
                x,y=totals[:,a],totals[:,b]
                ok=(x[:,j]>0)&(y[:,j]>0)&(y[:,k]>0)
                ratio=x[ok,k]*y[ok,j]/(y[ok,k]*x[ok,j])
                point=float(ratio[0]) if ok[0] else None
                random=ratio[int(ok[0]):]
                q=np.percentile(random,[2.5,97.5]).tolist() if len(random) else None
                result[pair][f+'_'+den]=dict(ratio=point,interval=q,
                                             empty_draws=len(totals)-1-len(random))
    return result


def resample(groups,seed,draws):
    """Paired cluster bootstrap. Chunk the large catalog rather than expanding rows."""
    rng=np.random.default_rng(seed)
    n=len(groups)
    assert n>0 and draws>=1
    result=[groups.sum(0,keepdims=True)]
    width=groups.shape[1]*groups.shape[2]
    mat=groups.reshape(n,width)
    for i in range(0,draws,100):
        m=min(draws-i,100)
        picked=rng.integers(n,size=(m,n))
        bins=(picked+np.arange(m)[:,None]*n).ravel()
        counts=np.bincount(bins,minlength=m*n).reshape(m,n)
        result.append((counts@mat).reshape(m,*groups.shape[1:]))
    return dict(clusters=n,seed=seed,draws=draws,
                ratios=compare(np.concatenate(result)))


def mass(root,fan,events):
    """Only the independently replayed extras, without the original lane."""
    ids,ix=np.unique(root,return_inverse=True)
    total=np.bincount(ix,weights=events/fan,minlength=len(ids))
    m=total.sum()
    square=total@total
    return dict(failed_resets=int(np.count_nonzero(total)),sum=float(m),
                sum_squares=float(square),effective_count=float(m*m/square) if square else None)


def describe(rows,root,slot,age,length,unsafe,timeout,draws=5000):
    assert rows.ndim==2 and rows.shape[1]==9 and len(rows)==len(root)==len(slot)==len(age)
    assert length.shape==unsafe.shape==timeout.shape==(len(rows),COPIES)
    assert unsafe.dtype==timeout.dtype==bool and not (unsafe&timeout).any()
    assert (length>0).all() and (age>=1).all()
    arm,r,task,lane,_,_,fan,_,_=rows.T
    assert ((arm>=0)&(arm<len(RULES))).all() and ((r>=0)&(r<ROUNDS)).all()
    assert ((task>=0)&(task<5)).all() and ((fan>=1)&(fan<=8)).all()
    steps=length.sum(1)
    facts=[e.sum(1) for e in (unsafe,unsafe&(length<=5),timeout)]
    values=np.stack((np.full(len(rows),COPIES),steps,*facts[:2]),1)
    by_rule={}
    for j,name in enumerate(RULES):
        keep=arm==j
        n=int(keep.sum())*COPIES
        if not n:
            raise ValueError('Empty replay arm')
        by_task=lambda a:np.bincount(task[keep],weights=a[keep],minlength=5).astype(int).tolist()
        total=int(steps[keep].sum())
        d=dict(continuations=n,unique_frames=len(np.unique((r*LANES+lane)[keep])),
               starts=len(np.unique(root[keep])),slots=len(np.unique(slot[keep])),
               mean_age=float(age[keep].mean()),steps=total,
               trials_by_task=by_task(values[:,0]),steps_by_task=by_task(steps),
               at_risk_steps_in_five=int(np.minimum(length[keep],5).sum()))
        for label,events in zip(METRICS,facts,strict=True):
            count=int(events[keep].sum())
            d[label]=dict(count=count,rate=count/n,by_task=by_task(events),
                          per_10000_steps=10000*count/total)
        if j>=4:
            d['safety_mass_of_added_replays']=mass(root[keep],fan[keep],facts[0][keep])
        by_rule[name]=d
    return dict(arms=by_rule,by_time=resample(grouped(rows,r//8,values),68271,draws),
                by_slot=resample(grouped(rows,slot,values),19720,draws))

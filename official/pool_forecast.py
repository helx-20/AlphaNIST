"""Compare possible proposals on the next chronological cohort, without changing the policy."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from fixed_five import TASKS
from global_transfer import stream,top
from pool_catalog import WIDTH,SEEDS
from pool_evidence import inputs
from pool_publish import OFFICIAL,BANK
from state_risk import digest,load


def cohort(birth,stop):
    # Each entry is the instant just before its first action. End for a 350-step path
    # born at stop-350 occurs at stop, just before the next policy's first step.
    assert stop>700 and stop%2==0
    half=stop//2
    return (birth>=0)&(birth<=half-350),(birth>=half)&(birth<=stop-350)


def durations(draws,clock,rank):
    at=draws['resets'][:,0].numpy().astype(np.int64)
    order=np.lexsort((at//WIDTH,at%WIDTH))
    seq=at[order]
    valid=np.diff(seq%WIDTH)==0
    origin,end=seq[:-1][valid],seq[1:][valid]
    birth=clock//(2*WIDTH)
    lane=clock%WIDTH
    assert np.all((clock//WIDTH)%2==rank)
    target=birth*WIDTH+lane
    lookup=origin.argsort()
    j=lookup[np.searchsorted(origin[lookup],target)]
    assert np.array_equal(origin[j],target)
    t=(end[j]-origin[j])//WIDTH
    assert 1<=t.min()<=t.max()<=350
    return t


def priors(attempts,failures,risk):
    assert np.all((0<=failures)&(failures<=attempts)) and failures.sum()>0
    assert np.isfinite(risk).all() and risk.min()>=0 and risk.max()<=1
    scale=float(failures.sum()/(attempts@risk))
    mean=np.clip(scale*risk,0.,1.)
    posterior=(failures+8.*mean)/(attempts+8.)
    assert np.array_equal(posterior[attempts==0],mean[attempts==0])
    return mean,posterior,scale


def proposal(score):
    assert np.isfinite(score).all() and score.min()>=0 and score.sum()>0
    x=.5/len(score)+.5*score/score.sum()
    assert abs(x.sum()-1)<1.e-10 and x.min()>=.5/len(score)
    return x


def forecast(held,score,p,q,r,tasks):
    n,safe,late,length=held
    bad=safe+late
    assert np.all((n>=bad)&(bad>=0)&(length>=n)&(length<=350*n))
    change=r/q
    w=p/q
    candidate=p/r
    assert (change>0).all() and np.isfinite(change).all()
    assert np.allclose(change*candidate,w,rtol=1.e-13,atol=0)
    steps=change@length
    target=bad@w
    step2=(w*candidate)@length
    failed2=(w*candidate)@bad
    raw=change@bad
    assert min(steps,failed2,step2,target,raw)>0
    step_ess=(w@length)**2/(steps*step2)
    root_ess=target**2/failed2
    assert 0<step_ess<=1.0000001 and 0<root_ess<=raw+1.e-6
    by_task=np.bincount(tasks,weights=change*length,minlength=5)
    top1=top(score,p,.01)
    top10=top(score,p,.10)
    return dict(ratio_to_logged=float(change@n/n.sum()),mean_duration=float(steps/(change@n)),
                raw_per_10k=float(10000*raw/steps),safety_per_10k=float(10000*(change@safe)/steps),
                timeout_per_10k=float(10000*(change@late)/steps),
                effective_failures_per_10k=float(10000*root_ess/steps),step_ess_fraction=float(step_ess),
                top1=float((top1*w)@bad/target),top10=float((top10*w)@bad/target),
                start_share=np.bincount(tasks,weights=r,minlength=5).tolist(),step_share=(by_task/steps).tolist())


def evaluate(history,held,ref):
    tasks,risk,p,q=ref
    mean,posterior,scale=priors(history[0],history[1]+history[2],risk)
    n,safe,late,_=held
    mass=p/q
    err={}
    for k,z in (('global_scale',mean),('history8',posterior)):
        bad=safe+late
        loss=z*z*(n-bad)+(1.-z)**2*bad
        err[k]=dict(brier=float(mass@loss/(mass@n)),predicted=float((mass*z)@n/(mass@n)),
                    observed=float(mass@bad/(mass@n)))
    candidates={}
    for name,score in [('uniform',np.ones_like(risk)),('linear',risk),('root',np.sqrt(risk)),
                       ('history8',posterior),('history8_root',np.sqrt(posterior))]:
        candidate=proposal(score)
        if name=='linear':
            np.testing.assert_allclose(candidate,q,rtol=1.e-13,atol=0.)
            candidate=q
        row=forecast(held,score,p,q,candidate,tasks)
        if name=='uniform':
            # No arbitrary priority among exactly tied scores.
            row.pop('top1')
            row.pop('top10')
        candidates[name]=row
    assert abs(candidates['linear']['raw_per_10k']-10000*(safe+late).sum()/held[3].sum())<1.e-10
    return dict(common_scale=scale,calibration=err,candidates=candidates)


def summarize(slot,cls,t,where,size):
    ix=slot[where]
    def histogram(x):
        return np.bincount(ix,weights=x[where].astype(np.float64),minlength=size)
    return np.stack([histogram(np.ones_like(t)),histogram(cls==1),histogram(cls==2),histogram(t)])


def split(root):
    path=Path('rank63u5000r0.json')
    record=json.loads(path.read_bytes())
    assert record['through']==55000 and record['parent']==OFFICIAL and record['catalog']==BANK
    assert record['arm']=='SearchPoolplainS66U5000'
    folder=root/'target20'/'search'/record['arm']
    ref=inputs(root)
    history=[]
    held=[]
    for j,seed in enumerate(SEEDS):
        p=folder/f'first-block-{seed}.pt'
        (clock,slot,cls),_,log=stream(p,seed,32000,ref)
        assert log==record['files'][j]
        t=durations(load(p)['draws'],clock,j)
        b=clock//(2*WIDTH)
        earlier,later=cohort(b,32000)
        assert not (earlier&later).any() and max(b[earlier]+t[earlier])<=16000
        assert min(b[later])>=16000 and max(b[later]+t[later])<=32000 and (t[cls==2]==350).all()
        for a,mask in ((history,earlier),(held,later)):
            a.append(summarize(slot,cls,t,mask,len(ref[0])))
    a,b=map(lambda x:np.sum(x,axis=0),(history,held))
    return ref,a,b


def run(root):
    path=Path('rank63u5000r0.json')
    ref,a,b=split(root)
    def totals(x):
        n,s,t,length=x.sum(1)
        return dict(completed=int(n),safety=int(s),timeout=int(t),steps=int(length),
                    visited=int((x[0]>0).sum()),failed_slots=int((x[1]+x[2]>0).sum()))
    return dict(parent=OFFICIAL,source=digest(path),tasks=list(TASKS),
                train_births=[0,15650],test_births=[16000,31650],history=totals(a),later=totals(b),
                projected_only=True,**evaluate(a,b,ref))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

"""When could a live inspection have selected a natural, unbranched trajectory?"""
from pathlib import Path
import json
import sys

import numpy as np
from drift_plan import WARM,CLOCK,ROUNDS,HORIZON,TICKS,LANES,ranks
from drift_source import bindings
from drift_report import check_stream
from five import TASKS
from score_split import scales
from score_capacity import accept
from state_risk import load,digest


def opportunities(task,age,score,cut,first,period):
    """No outcomes. Every source here has unit weight, with no earlier copies."""
    assert task.shape==age.shape==score.shape and 0<=first<len(age) and period>0
    assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
    assert ((task>=0)&(task<len(cut))).all() and (age>=0).all()
    rank=np.zeros_like(age,dtype=np.int16)
    score_only=rank.copy()
    limited=rank.copy()
    for t in range(first,len(task)):
        for k,c in enumerate(cut):
            eligible=task[t]==k
            active=np.flatnonzero(eligible&(age[t]>0))
            room=int((eligible&(age[t]==0)).sum())//2
            if (t-first)%period==0:
                rank[t]+=ranks(score[t],active,False)
            a,b=accept(score[t,active],room,c)
            score_only[t,active]=a-1
            limited[t,active]=b-1
    assert not (limited>score_only).any() and not (rank[age==0]|score_only[age==0]).any()
    return dict(rank=rank,score_request=score_only,score_issued=limited)


def count(tape,task,extra,first,horizon):
    """Link every frame to its own terminal without including an adjacent reset."""
    root,slot,age,done,failed,safety=np.moveaxis(tape,-1,0)
    assert task.shape==age.shape and (age>=0).all() and (age<horizon).all()
    last=len(age)-horizon
    assert 0<=first<=last and not age[0].any()
    assert np.array_equal(age[1:],(age[:-1]+1)*(1-done[:-1]))
    assert np.array_equal(root[1:]!=root[:-1],done[:-1]==1)
    assert ((safety>=0)&(safety<=failed)&(failed<=done)&(done<=1)).all()
    assert (age[done==0]+1<horizon).all()
    start=np.arange(len(age))[:,None]-age
    keep=(start>=first)&(start<=last)
    t,j=np.nonzero(keep&(done>0))
    ids=root[t,j]
    assert len(ids)==len(np.unique(ids))==int((age[first:last+1]==0).sum())
    assert np.array_equal(root[start[t,j],j],ids)
    task_id=task[t,j]
    n=age[t,j]+1
    assert np.array_equal(task[start[t,j],j],task_id)
    modes={'safety':safety[t,j]>0,'timeout':failed[t,j]>safety[t,j],'success':failed[t,j]==0}
    assert np.all((~modes['timeout'])|(n==horizon))
    def totals(mask):
        return dict(count=int(mask.sum()),by_task=np.bincount(task_id[mask],minlength=5).tolist())
    def report(chosen):
        ret={}
        for kind,mask in modes.items():
            hit=mask&chosen
            ret[kind]=totals(hit)
        return ret
    opportunities={}
    both={}
    assert int(n.sum())==int(keep.sum())
    for key,v in extra.items():
        assert v.shape==task.shape and (v>=0).all() and not v[age==0].any()
        u,k=np.nonzero(keep&(v>0))
        lookup=np.full(int(root.max())+1,-1,dtype=np.int64)
        lookup[ids]=np.arange(len(t))
        q=lookup[root[u,k]]
        assert (q>=0).all() and np.array_equal(j[q],k)
        assert np.array_equal(slot[t[q],k],slot[u,k])
        remaining=t[q]-u+1
        assert ((remaining>=1)&(remaining<n[q])).all()
        nearest=np.full(len(t),horizon+1,dtype=int)
        np.minimum.at(nearest,q,remaining)
        selected=nearest<=horizon
        assert selected.sum()==len(np.unique(q))
        both[key]=nearest
        opportunities[key]=dict(source_frames=len(q),copies=int(v[u,k].sum()),
                                selected=int(selected.sum()),ever=report(selected),
                                within32=report(nearest<=32),within5=report(nearest<=5))
    overlap={}
    if 'rank' in both and 'score_issued' in both:
        for h in (5,32,horizon):
            label='ever' if h==horizon else f'within{h}'
            a,b=both['rank']<=h,both['score_issued']<=h
            overlap[label]={k:totals(modes['safety']&mask) for k,mask in
                            [('neither',~a&~b),('rank_only',a&~b),('both',a&b),('score_only',~a&b)]}
    return dict(first=first,last=last,episodes=len(t),actions=int(n.sum()),base=report(n>=1),
                safety_on_first=totals(modes['safety']&(n==1)),rules=opportunities,safety_overlap=overlap)


def run(root,it):
    cfg,model,panel,_,_=bindings(root,it)
    source=root/'balanced20'/f'drift{it}'/'sources.pt'
    d=load(source)
    assert cfg==d['cfg'] and digest(model)==cfg['sha']
    check=check_stream(d,load(panel)['bank']['cells'].long())[-1]
    x=d['tape'].numpy()
    slot,age=x[:,:,1],x[:,:,2]
    assert age.shape==(TICKS,LANES)
    task=d['cells'].numpy()[slot]%5
    extra=opportunities(task,age,d['stream'].numpy(),scales(),WARM,CLOCK)
    assert np.array_equal(extra['rank'][WARM::CLOCK][:ROUNDS],d['assigned'][2].numpy())
    region=slice(WARM,WARM+CLOCK*ROUNDS)
    c=check['capacity_without_repeat_splits']['totals']
    assert extra['score_request'][region].sum()==c['requested']
    assert extra['score_issued'][region].sum()==c['issued']
    result=count(x,task,extra,WARM,HORIZON)
    assert result['last']==WARM+CLOCK*(ROUNDS-1)
    return dict(it=it,policy=cfg['sha'],classifier=cfg['score_sha']['equal'],source=digest(source),
                tasks=list(TASKS),period=CLOCK,horizon=HORIZON,**result)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

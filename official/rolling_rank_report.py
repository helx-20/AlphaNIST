"""Trigger opportunities on a natural, uncapped rolling stream with frozen policy."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from matched import sha
from rolling_rank import COLUMNS,SCORES
from state_risk import load,auc
from target_calibration import selection


def request(scores,group,active):
    """All lanes are unbranched, so requested fan is feasible at every inspection."""
    live=np.flatnonzero(active)
    g=group[live]
    # Lexicographic order breaks ties by the lane order, like stable descending argsort.
    ix=np.lexsort((-scores[live],g))
    n=np.bincount(g)
    rank=np.arange(len(ix))-(np.cumsum(n)-n)[g[ix]]
    size=n[g[ix]]
    extra=np.zeros(len(scores),dtype=np.int8)
    extra[live[ix]]=np.select([rank<size//100,rank<3*size//100,rank<size//10],[7,3,1],default=0)
    assert np.array_equal(np.bincount(group[extra>0],minlength=len(n)),n//10)
    assert np.array_equal(np.bincount(group[extra==7],minlength=len(n)),n//100)
    assert np.array_equal(np.bincount(group[extra>=3],minlength=len(n)),3*n//100)
    assert np.all(2*np.bincount(group,weights=extra,minlength=group.max()+1)[:len(n)]+n//10<=n)
    return extra


def compare(unsafe,slots,a,b):
    gaps=(b.astype(int)-a.astype(int))[unsafe]
    codes,idx=np.unique(slots[unsafe],return_inverse=True)
    rng=np.random.default_rng(66137)
    resample=rng.integers(0,len(codes),(5000,len(codes)))
    changes=np.bincount(idx,weights=gaps)[resample].sum(1)/np.bincount(idx)[resample].sum(1)
    return dict(gained=int((gaps==1).sum()),lost=int((gaps==-1).sum()),
                change_pp=float(100*gaps.mean()),interval_pp=np.percentile(100*changes,[2.5,97.5]).tolist())


def report(data):
    cfg=data['cfg']
    assert data['columns']==list(COLUMNS)
    rows=data['rows'].numpy()
    t,n,c=rows.shape
    assert cfg['n']==n and len(COLUMNS)==c and np.isfinite(rows).all()
    assert np.isin(rows[:,:,3:6],[0,1]).all() and (rows[:,:,:3]%1==0).all()
    assert ((rows[:,:,6:]>=0)&(rows[:,:,6:]<=1)).all()
    ids,slot,age,done,fail,unsafe=rows[:,:,:6].astype(np.int64).transpose(2,0,1)
    assert (done>=fail).all() and (fail>=unsafe).all()
    assert ((fail==unsafe)|(age+1==cfg['horizon'])).all()
    assert np.array_equal(ids[0],np.arange(n)) and not age[0].any()
    assert np.array_equal(age[1:],(age[:-1]+1)*(1-done[:-1]))
    assert np.array_equal(ids[1:]!=ids[:-1],done[:-1].astype(bool))
    assert (ids[1:]>=ids[:-1]).all() and (age<cfg['horizon']).all()
    tape=data['tape']
    states=tape.numpy()
    cells=data['cells']
    assert len(states)==int(done.sum())+n and ids.max()<len(states)
    assert np.array_equal(slot,states[ids])
    # CUDA and CPU generators need not produce the same draws. Verify every
    # live assignment against its ticket and the cohort against the saved reference.
    begins=ids[age==0]
    assert np.array_equal(np.sort(begins),np.arange(len(tape)-done[-1].sum()))
    assert (ids[done!=0].size==np.unique(ids[done!=0]).size)
    chosen=selection(cells[tape]%5,cfg['per_task'])
    assert torch.equal(chosen,data['wanted'])
    use=np.zeros(len(tape),dtype=bool)
    use[:len(chosen)]=chosen.numpy()
    total=int(use.sum())
    assert total==5*cfg['per_task']
    assert np.all(np.bincount(ids[done>0],minlength=len(states))[:len(chosen)]==1)
    # Age and terminal action index refer to the same original reset on every row.
    end=done.flatten()>0
    root=ids.flatten()
    live=use[root]
    length=np.zeros(len(states),dtype=int)
    length[root[end]]=age.flatten()[end]+1
    assert np.array_equal(np.bincount(root,minlength=len(states))[use],length[use])
    remaining=length[root]-age.flatten()
    assert (remaining[live]>0).all()
    safety=np.zeros_like(use)
    safety[root[end]]=unsafe.flatten()[end].astype(bool)
    timeout=np.zeros_like(use)
    timeout[root[end]]=(fail>unsafe).flatten()[end]
    safety&=use
    timeout&=use
    task=cells.numpy()[slot]%5
    tick=np.arange(t).repeat(n)
    group=tick*5+task.flatten()
    active=age.flatten()>0
    elig=active&live
    result=dict(starts=total,safety=int(safety.sum()),timeout=int(timeout.sum()),
                safety_slots=len(np.unique(states[safety])),first_action_safety=int((safety&(length==1)).sum()),
                ticks=t,steps=t*n,enrolled_steps=int(live.sum()),arms={})
    hits={p:{} for p in (32,8,1)}
    for j,name in enumerate(SCORES):
        s=rows[:,:,6+j].flatten()
        extra=request(s,group,active)
        assert not extra[~active].any()
        start=live&~active
        assert start.sum()==total
        arm=dict(start_safety_auc=auc(torch.tensor(safety[root[start]]).long(),torch.tensor(s[start])),
                 all_safety_auc=auc(torch.tensor(safety[root[live]]).long(),torch.tensor(s[live])))
        for p in hits:
            inspect=elig&(tick%p==0)
            high=inspect&(extra>0)
            last=inspect&(remaining<=5)
            found=last&(extra>0)
            can=np.bincount(root[last],minlength=len(states))>0
            yes=np.bincount(root[found],minlength=len(states))>0
            hits[p][name]=yes
            assert (yes<=can).all() and not yes[~use].any()
            ss=safety[root[high]]
            tt=timeout[root[high]]
            arm[p]=dict(eligible_safety=int((safety&can).sum()),hit_safety=int((safety&yes).sum()),
                        eligible_timeout=int((timeout&can).sum()),hit_timeout=int((timeout&yes).sum()),
                        active_inspections=int(inspect.sum()),high=int(high.sum()),
                        high_safety=int(ss.sum()),high_timeout=int(tt.sum()),
                        requests=int(extra[high].sum()),safety_requests=int(extra[high][ss].sum()),
                        timeout_requests=int(extra[high][tt].sum()))
        result['arms'][name]=arm
    result['paired']={p:{b+'_minus_'+a:compare(safety,states,h[a],h[b])
                      for a,b in [('binary','safety'),('safety','equal'),('binary','equal')]}
                      for p,h in hits.items()}
    return result


def run(path):
    data=load(path)
    cfg=data['cfg']
    assert cfg['factor']==0 and cfg['horizon']==350 and cfg['n']==2560 and cfg['per_task']==8192
    root=path.parents[2]
    for key,file in zip(SCORES,('StableScale20','StableCause20','StableEqual20'),strict=True):
        assert cfg['score_sha'][key]==sha(root/'rollouts'/(file+'.pt'))
    base=load(root/'balanced20/calibration53/control.pt')
    assert torch.equal(base['issued'],data['tape'][:len(base['issued'])])
    assert torch.equal(base['wanted'],data['wanted']) and torch.equal(base['cells'],data['cells'])
    return dict(config=cfg,stream=sha(path),signature=data['signature'],**report(data))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

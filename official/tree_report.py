"""Reconstruct recursive split forests and reconcile cost and outcomes per task."""
from ast import literal_eval
from pathlib import Path
import sys
import json
import numpy as np
import torch
from matched import sha
from tree_split import WEIGHTS, FIELDS
from tree_slots import summarize_slots
from failure_mass import summary as concentration,combine


def rate(z):
    s,d,f=map(int,z)
    return dict(steps=s,done=d,failed=f,raw10k=10000*f/s if s else None,
                per_completion=f/d if d else None)


def group(z):
    return dict(branch=rate(z[:4].sum(0)),rest=rate(z[4:].sum(0)),all=rate(z.sum(0)),
                by_weight={str(w):rate(a) for w,a in zip(WEIGHTS,z,strict=True)})


def causes(data,root,task,branch,src,repeat,failed,closed,age,duration,weight):
    """Count each terminal, then deduplicate either by reset or by (reset, cause)."""
    groups=data['slot_totals']['counts'].numpy().sum(1)
    safety=failed & (age+duration<350)
    if 'safety' in data:
        flags=data['safety'].numpy()
        assert flags.dtype==bool and flags.shape==failed.shape
        assert (flags<=failed).all() and (safety<=flags).all()
        safety=flags
    # Legacy sidecars are usable only when the independent safety totals prove
    # that no failure exactly at the horizon was a safety failure.
    assert groups[0,3]==safety[branch].sum() and groups[2,3]==safety[~branch].sum()
    timeout=failed & ~safety
    assert np.all((age+duration)[timeout]==350)
    first=np.flatnonzero(src & ~repeat)
    def count(mask):
        return np.bincount(root[branch&mask],minlength=len(root))[first]
    sf=count(safety)
    to=count(timeout)
    ok=count(closed & ~failed)
    alive=count(data['end'].numpy()==0)
    assert ((sf+to+ok+alive>=2)&(sf+to+ok+alive<=16)).all()
    assert int(sf.sum()+to.sum())==int(failed[branch].sum())
    def group_stats(selected):
        s,t,r,a=sf[selected],to[selected],ok[selected],alive[selected]
        both=(s>0)&(t>0)
        return dict(roots=len(s),with_safety=int((s>0).sum()),with_timeout=int((t>0).sum()),
                    with_both_causes=int(both.sum()),with_failure_and_success=int(((s+t>0)&(r>0)).sum()),
                    all_timeout_complete=int(((t>0)&(s+r+a==0)).sum()),
                    all_safety_complete=int(((s>0)&(t+r+a==0)).sum()),
                    timeout_leaves_all_timeout_roots=int(t[s+r+a==0].sum()),
                    failures=int((s+t).sum()),safety=int(s.sum()),timeout=int(t.sum()),
                    repeat_safety=int(np.maximum(s-1,0).sum()),repeat_timeout=int(np.maximum(t-1,0).sum()),
                    censored_roots=int((a>0).sum()))
    def total(mask):
        return dict(safety=int(safety[mask].sum()),timeout=int(timeout[mask].sum()),
                    weighted_safety=float(weight[mask&safety].astype(float).sum()),
                    weighted_timeout=float(weight[mask&timeout].astype(float).sum()))
    # Ordinary terminals each have a separate unit-weight root. Low survivors
    # also have separate roots, even though their group id references a source.
    slots=data['slot_totals']['counts'].numpy()
    origin=None
    if 'segment_slots' in data:
        origin=data['segment_slots'].numpy()
        cells=data['slot_totals']['cells'].numpy()
        assert origin.shape==root.shape and ((0<=origin)&(origin<len(cells))).all()
        assert np.array_equal(cells[origin]%5,task)
        assert np.array_equal(origin[branch],origin[root[branch]])
        for sel,i in ((branch,0),(~branch,2)):
            for outcome,col in ((closed,1),(failed,2),(safety,3)):
                assert np.array_equal(np.bincount(origin[sel&outcome],minlength=len(cells)),slots[i,:,col])
    def mass(mask,ordinary):
        leaf=weight[mask].astype(float)
        use=mask & branch
        by_root=np.bincount(root[use],weights=weight[use],minlength=len(root))[first]
        assert (by_root<=1).all()
        surv=int((mask & ~branch).sum())
        extra=int(ordinary.sum())
        roots=np.count_nonzero(by_root)+surv+extra
        total=extra+leaf.sum()
        assert total==extra+by_root.sum()+2*surv
        slot_sq=n_slots=None
        if origin is not None:
            pooled=ordinary+np.bincount(origin[mask],weights=leaf,minlength=len(ordinary))
            assert pooled.sum()==total
            slot_sq=pooled@pooled
            n_slots=np.count_nonzero(pooled)
        return concentration(len(leaf)+extra,roots,n_slots,total,extra+leaf@leaf,
                             extra+4*surv+by_root@by_root,slot_sq)
    masses=dict(any=mass(failed,slots[1,:,2]),safety=mass(safety,slots[1,:,3]),
                timeout=mass(timeout,slots[1,:,2]-slots[1,:,3]))
    assert masses['any']['mass']==masses['safety']['mass']+masses['timeout']['mass']
    z=group_stats(np.ones(len(first),dtype=bool))
    assert z['failures']-int(((sf+to)>0).sum())==z['repeat_timeout']+z['repeat_safety']+z['with_both_causes']
    return dict(method='recorded' if 'safety' in data else 'reconstructed_and_checked',
                failure_weights=masses,all=z,by_task=[group_stats(task[first]==j) for j in range(5)],
                branch=total(branch),survivor=total(~branch),
                ordinary=dict(safety=int(groups[1,3]),timeout=int(groups[1,2]-groups[1,3])),
                by_children={str(m):group_stats(sf+to+ok+alive==m) for m in range(2,17)})


def rank_check(path,rank,ticks,block=3200,*,period=32,ratios=None):
    assert period in (8,32)
    data=torch.load(path,map_location='cpu',weights_only=True)
    assert data['rank']==rank and data['ticks']==ticks and data['fields']==list(FIELDS)
    x=data['rows'].numpy()
    end=data['end'].numpy()
    assert x.shape==(len(end),len(FIELDS)) and 0<len(x)<2**24 and np.isfinite(x).all()
    def ints(col):
        v=x[:,col].astype(np.int32)
        assert np.array_equal(v,x[:,col])
        return v
    t,task,age,parent,g,role,tier,discard=[ints(j) for j in (0,1,2,4,5,6,7,9)]
    weight=x[:,3]
    score=x[:,8]
    low=x[:,10]
    assert ((t>=period)&(t%period==0)&(t<ticks)).all() and (np.diff(t)>=0).all()
    assert ((task>=0)&(task<5)&(age>0)&(age<350)).all()
    assert ((score>=0)&(score<=1)&(low>=0)&(low<=1)).all()
    assert np.isin(tier,[2,4,8]).all() and np.isin(role,[0,1,2]).all()
    assert np.isin(weight,WEIGHTS).all() and (weight!=1).all()
    idx=np.arange(len(end),dtype=np.int32)
    assert ((g>=1)&(g<=idx+1)&(parent>=0)&(parent<=idx)).all()
    g=g-1
    src=role==0
    cp=role==1
    keep=role==2
    branch=~keep
    assert (src[g]).all() and np.array_equal(src,idx==g)
    assert np.array_equal(t,t[g]) and np.array_equal(task,task[g]) and np.array_equal(tier,tier[g])
    assert np.array_equal(weight==2,keep)
    assert (discard[cp]>0).all() and (discard[cp]<350).all() and not discard[~cp].any()
    assert (low[cp]<=score[cp]).all() and (score[keep]<=score[g[keep]]).all()
    assert np.array_equal(age[cp],age[g[cp]]) and np.array_equal(parent[cp],parent[g[cp]])
    assert np.array_equal(score[cp],score[g[cp]]) and not parent[keep].any()
    assert np.array_equal(weight[cp],weight[g[cp]])
    assert np.array_equal(g[cp],g[keep])
    # Positive means terminal, negative means replaced by children, zero is censored.
    closed=end>0
    failed=closed & (end%2==1)
    stop=np.where(closed,end//2,np.where(end<0,-end,ticks)).astype(np.int32)
    duration=stop-t
    assert (duration>0).all() and (age+duration<=350).all() and (stop<=ticks).all()
    assert ((age+duration<350)|closed).all()
    repeat=src & (parent>0)
    previous=parent[repeat]-1
    assert np.array_equal(np.sort(previous),np.flatnonzero(end<0))
    assert branch[previous].all() and np.array_equal(t[repeat],stop[previous])
    assert np.array_equal(task[repeat],task[previous])
    assert np.array_equal(age[repeat],age[previous]+duration[previous])
    fan=1+np.bincount(g[cp],minlength=len(x))
    assert np.isin(fan[src],[2,4,8]).all() and (fan[src]<=tier[src]).all()
    prior=np.ones(len(x),dtype=weight.dtype)
    prior[repeat]=weight[previous]
    assert np.array_equal(fan[src]*weight[src],prior[src])
    assert (weight[branch]>=1/16).all()
    # Trace every high segment back to its first (unit-weight) split.
    root=g.copy()
    depth=np.ones(len(x),dtype=np.int32)
    for _ in range(3):
        active=branch & (parent[root]>0)
        depth[active]+=1
        root[active]=g[parent[root[active]]-1]
    assert not parent[root[branch]].any()
    assert (weight[branch]<=np.exp2(-depth[branch].astype(float))).all()
    # At the cutoff, terminal and still-running leaves together carry unit mass per root.
    leaf=branch & (end>=0)
    assert np.array_equal(np.bincount(root[leaf],weights=weight[leaf],minlength=len(x)),(src & (parent==0)).astype(int))
    counts=np.bincount(root[failed & branch],minlength=len(x))
    assert counts.max()<=16
    # Rebuild every time bucket from disjoint suffix lifetimes.
    widx=np.searchsorted(WEIGHTS,weight)
    key=5*widx+task
    nw=len(WEIGHTS)
    buckets=[]
    for lo in range(0,ticks,block):
        hi=min(ticks,lo+block)
        steps=(np.minimum(hi,stop)-np.maximum(lo,t)).clip(min=0)
        done=closed & (stop>lo) & (stop<=hi)
        z=np.stack([np.bincount(key,weights=y,minlength=nw*5) for y in (steps,done,done&failed)],1)
        buckets.append(z.reshape(nw,5,3).astype(np.int64))
    # Time since the latest split. These are segment-local counts even at short periods.
    def summary(mask):
        return dict(segments=int(mask.sum()),steps=int(duration[mask].sum()),done=int((mask&closed).sum()),
                    failed=int((mask&failed).sum()),resplit=int((mask&(end<0)).sum()),
                    censored=int((mask&(end==0)).sum()),
                    failed_within={k:int((mask&failed&(duration<=k)).sum()) for k in (5,10,20)})
    out=dict(digest=sha(path),copies=int(cp.sum()),events=int(src.sum()),roots=int((src&~repeat).sum()),
             repeat_events=int(repeat.sum()),dropped_prefix_steps=int(discard.sum()),
             failed_roots=int((counts>0).sum()),multiple_failure_roots=int((counts>=2).sum()),
             failed_leaves=int(counts.sum()),max_failures_one_root=int(counts.max()),
             branch=summary(branch),survivor=summary(keep),source=summary(src),copy=summary(cp),
             by_depth={i:summary(branch & (depth==i)) for i in range(1,5)},
             requested_fan={i:int((src & (tier==i)).sum()) for i in (2,4,8)},
             actual_fan={i:int((src & (fan==i)).sum()) for i in (2,4,8)})
    assert out['events']==out['roots']+out['repeat_events']
    assert out['copies']==sum((i-1)*v for i,v in out['actual_fan'].items())
    if data.get('slot_totals') is not None:
        by_group,summary_slots=summarize_slots(data['slot_totals'],rank)
        total=np.sum(buckets,axis=0)
        assert np.array_equal(by_group[0],total[:4].sum(0))
        assert np.array_equal(by_group[2],total[5])
        out['causes']=causes(data,root,task,branch,src,repeat,failed,closed,age,duration,weight)
        if ratios is not None:
            from joint_mass import rebuild
            out['joint']=rebuild(data,ratios,duration,root,branch,failed)
            out['joint']['cuts']=int((cp&(t%32!=0)).sum())
        out['slot_totals']=summary_slots
        out['ordinary_slots_by_task']=by_group[1].tolist()
    return np.stack(buckets),out


def check(log,prefix,ticks=32000,block=3200):
    lines=log.read_text().splitlines()
    row,=[s for s in lines if s.startswith('SPLIT_FINAL ')]
    _,cut,n,by_rank=row.split(' ',3)
    copies=literal_eval(by_rank)
    assert int(cut)==ticks and len(copies)==2 and sum(copies)==int(n) and min(copies)>0
    assert len([s for s in lines if s.startswith('TREE_START ')])==2
    reports=[]
    recovered=0
    for i,want in enumerate(copies):
        x,stats=rank_check(Path(f'{prefix}-{i}.pt'),i,ticks,block)
        assert stats['copies']==want
        recovered=recovered+x
        reports.append(stats)
    agg={name:sum(q[name] for q in reports) for name in
         ('copies','events','roots','repeat_events','dropped_prefix_steps','failed_roots',
          'multiple_failure_roots','failed_leaves')}
    agg['extra_failures_on_same_root']=agg['failed_leaves']-agg['failed_roots']
    for k in ('actual_fan','requested_fan'):
        agg[k]={i:sum(r[k][i] for r in reports) for i in (2,4,8)}
    assert all('slot_totals' in r for r in reports)
    tally=[r['causes']['all'] for r in reports]
    agg['branch_causes']={k:sum(q[k] for q in tally) for k in tally[0]}
    agg['failure_weights']={name:combine([q['causes']['failure_weights'][name] for q in reports])
                            for name in ('any','safety','timeout')}
    bc=agg['branch_causes']
    assert bc['repeat_timeout']+bc['repeat_safety']+bc['with_both_causes']==agg['extra_failures_on_same_root']
    assert bc['failures']==agg['failed_leaves']
    slot_rows=[r['slot_totals']['all'] for r in reports]
    agg['distinct_failed_slots']=sum(a['failed_slots'] for a in slot_rows)
    agg['first_contact_failures']=sum(a['contact_on_first'] for a in slot_rows)
    agg['five_action_contact_failures']=sum(a['contact_in_five'] for a in slot_rows)
    assert sum(a['steps'] for a in slot_rows)==8192*ticks
    m=agg['failure_weights']['any']
    assert m['events']==sum(a['failed'] for a in slot_rows)
    assert m['roots']==m['events']-agg['extra_failures_on_same_root']
    assert m['slots'] in (None,agg['distinct_failed_slots'])
    windows=[s.split(' ',2)[1:] for s in lines if s.startswith('TREE_BUCKETS ')]
    assert [int(t) for t,_ in windows]==list(range(block,ticks+1,block))
    if not windows:
        return dict(counts=agg,ranks=reports)
    z=np.array([literal_eval(v) for _,v in windows],dtype=np.int64)
    assert (z>=0).all() and (z[:,:,:,1:]<=z[:,:,:,:2]).all()
    assert np.array_equal(z[:,:4],recovered[:len(z),:4]) and np.array_equal(z[:,5],recovered[:len(z),5])
    assert not recovered[:,4].any()
    risk=[s.split(' ',2)[1:] for s in lines if s.startswith('RISK_WINDOW ')]
    assert [t for t,_ in risk]==[t for t,_ in windows]
    for b,(_,v) in zip(z,risk,strict=True):
        a=literal_eval(v)
        w=np.array(WEIGHTS)[:,None,None]
        assert b[:,:,0].sum()==8192*block
        assert np.array_equal(b.sum(0),[[r['steps'],r['done'],r['failed']] for r in a])
        assert np.array_equal((w*b).sum(0)[:,[0,2]],[[r['weighted_steps'],r['weighted_failed']] for r in a])
        assert np.allclose((w*w*b).sum(0)[:,0],[r['weighted_steps']**2/r['step_ess'] for r in a])
    total=z.sum(0)
    groups=group(total.sum(1))
    if ticks%block==0:
        assert np.array_equal(np.sum([r['ordinary_slots_by_task'] for r in reports],axis=0),total[4])
        assert sum(a['failed'] for a in slot_rows)==groups['all']['failed']
        assert groups['branch']['failed']==agg['failed_leaves']
        agg['failed_lineages']=groups['all']['failed']-agg['extra_failures_on_same_root']
        assert m['roots']==agg['failed_lineages']
        assert m['mass']==np.asarray(WEIGHTS)@total[:,:,2].sum(1)
        assert m['leaf_sq']==np.square(WEIGHTS)@total[:,:,2].sum(1)
    return dict(counts=agg,ranks=reports,weights=groups,
                by_window=[group(x.sum(1)) for x in z],by_task=[group(total[:,i]) for i in range(5)])


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),indent=2,allow_nan=False))

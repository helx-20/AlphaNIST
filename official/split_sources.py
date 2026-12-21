"""Safety of actual new children by requested tier and realized fan, after ledger verification."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from matched import sha
from state_risk import load
from tree_split import FIELDS


def propagate(parent,weight,end,safe,timeout):
    """Recover the fractions of each segment's mass ending in safety, timeout, success or censoring."""
    assert np.isin(weight,[1/16,1/8,1/4,1/2,2]).all()
    closed=end>0
    assert ((~(safe|timeout))|closed).all() and not (safe&timeout).any()
    # parent holds 1-based segment ids. A child always has strictly smaller
    # weight. Fold each child into its parent exactly once, smallest first.
    v=np.zeros((len(weight),4),np.float32)
    for i,mask in enumerate((safe,timeout,closed&~(safe|timeout))):
        v[mask,i]=weight[mask]
    active=parent>0
    assert (parent[active]-1<np.flatnonzero(active)).all()
    assert (weight[active]<weight[parent[active]-1]).all()
    assert not active[weight>=.5].any()
    v[end==0,3]=weight[end==0]
    children=np.flatnonzero(active)
    up=parent[children]-1
    for w in (1/16,1/8,1/4):
        sel=weight[children]==w
        np.add.at(v,up[sel],v[children[sel]])
    assert np.array_equal(v.sum(1),weight)
    v/=weight[:,None]
    return v


def rows(x,end,safe,ticks,period):
    assert period in (8,32) and ticks%period==0
    assert x.shape==(len(end),len(FIELDS)) and safe.shape==end.shape and safe.dtype==bool
    def ints(j):
        a=x[:,j].astype(np.int32)
        assert np.array_equal(a,x[:,j])
        return a
    t,task,age,parent,g,role,tier=[ints(j) for j in (0,1,2,4,5,6,7)]
    g-=1
    weight=x[:,3]
    assert (t%period==0).all() and ((t>=period)&(t<=ticks-period)).all()
    assert ((age>0)&(age<350)&(age<=t)).all() and ((task>=0)&(task<5)).all()
    assert np.isin(role,(0,1,2)).all() and ((g>=0)&(g<len(x))).all()
    closed=end>0
    failed=closed & (end%2==1)
    stop=np.where(closed,end//2,np.where(end<0,-end,ticks))
    duration=stop-t
    assert (duration>0).all() and (stop<=ticks).all() and (age+duration<=350).all()
    assert (duration[~closed]>=period).all() and (safe<=failed).all()
    timeout=failed&~safe
    assert (age[timeout]+duration[timeout]==350).all()
    src=np.flatnonzero(role==0)
    cp=np.flatnonzero(role==1)
    assert len(src)>0 and (g[src]==src).all()
    assert (role[g[cp]]==0).all() and (parent[cp]==parent[g[cp]]).all()
    for field in (t,task,age,weight,tier):
        assert (field[cp]==field[g[cp]]).all()
    assert ((role==2)==(weight==2)).all()
    assert np.array_equal(np.sort(parent[src][parent[src]>0]-1),np.flatnonzero(end<0))
    # A repeated child belongs to its immediate parent, never to a low survivor.
    children=np.flatnonzero(parent>0)
    up=parent[children]-1
    assert np.array_equal(t[children],-end[up])
    assert np.array_equal(age[children],age[up]+duration[up])
    assert np.array_equal(task[children],task[up])
    v=propagate(parent,weight,end,safe,timeout)
    # Eligibility depends only on the inspection time and the clock already
    # observed at selection. Never condition on whether a failure arrived.
    complete=t[src]+350-age[src]<=ticks
    assert not v[src[complete],3].any()
    assert not v[cp[t[cp]+350-age[cp]<=ticks],3].any()
    def per_source(a):
        return np.bincount(g[cp],weights=a[cp],minlength=len(x))[src]
    extra=np.bincount(g[cp],minlength=len(x))[src]
    actual=extra+1
    requested=tier[src]
    assert np.isin(actual,[2,4,8]).all() and np.isin(requested,[2,4,8]).all()
    assert (actual<=requested).all()
    prior=weight[src]*actual
    assert np.array_equal(prior,np.where(parent[src]>0,weight[parent[src]-1],1.))
    allowed=np.minimum(requested,16*prior)
    assert (actual<=allowed).all()
    # The next inspection cannot occur in the first five actions.
    quick=safe&(duration<=5)
    fast=per_source(quick)
    values=dict(events=np.ones_like(src),copies=extra,
                reduced_by_floor=requested-allowed,reduced_by_pool=allowed-actual,
                score_sum=x[src,8],age_sum=age[src],
                source_first5=quick[src],copy_first5=fast,
                copy_hit_source_missed=(fast>0)&~quick[src],
                copy_missed_source_hit=(fast==0)&quick[src],
                source_segment_safety=safe[src],copy_segment_safety=per_source(safe),
                eligible_events=complete,eligible_copies=complete*extra,
                source_safety=complete*v[src,0],copy_safety=complete*per_source(v[:,0]),
                source_timeout=complete*v[src,1],copy_timeout=complete*per_source(v[:,1]))
    # Group by source. Keep task and both requested and realized fan in each cell.
    key=((task[src]*2+(parent[src]>0))*10+requested)*10+actual
    summary={name:np.bincount(key,weights=arr) for name,arr in values.items()}
    out=[]
    for k in np.flatnonzero(summary['events']):
        m={name:float(y[k]) if name in ('score_sum','source_safety','copy_safety','source_timeout','copy_timeout')
           else int(y[k]) for name,y in summary.items()}
        assert m['copies']==(k%10-1)*m['events']
        assert m['eligible_copies']==(k%10-1)*m['eligible_events']
        assert m['reduced_by_floor']+m['reduced_by_pool']==(k//10%10-k%10)*m['events']
        out.append(dict(task=int(k//200),repeat=bool(k//100%2),tier=int(k//10%10),fan=int(k%10),**m))
    return out


def analyze(paths,digests,ticks,period,counts):
    all_rows=[]
    for rank,(path,digest) in enumerate(zip(paths,digests,strict=True)):
        assert sha(path)==digest
        data=load(path)
        assert data['fields']==list(FIELDS) and data['ticks']==ticks and data['rank']==rank
        all_rows.extend(rows(data['rows'].numpy(),data['end'].numpy(),data['safety'].numpy(),ticks,period))
    pooled={}
    for r in all_rows:
        key=tuple(r[k] for k in ('task','repeat','tier','fan'))
        if key not in pooled:
            pooled[key]=r.copy()
        else:
            for k in r:
                if k not in ('task','repeat','tier','fan'):
                    pooled[key][k]+=r[k]
    table=[pooled[k] for k in sorted(pooled)]
    def total(field,**where):
        return sum(r[field] for r in table if all(r[k]==w for k,w in where.items()))
    for field in ('events','copies'):
        assert total(field)==counts[field]
    assert total('events',repeat=True)==counts['repeat_events']
    assert total('source_segment_safety')+total('copy_segment_safety')==counts['branch_causes']['safety']
    for key,t in [('actual_fan','fan'),('requested_fan','tier')]:
        for n in (2,4,8):
            assert total('events',**{t:n})==counts[key][str(n)]
    return dict(ticks=ticks,period=period,digests=digests,cells=table)


def report(root,record):
    if 'tree_audit' in record:
        a=record['tree_audit']
        paths=[root/'runA'/f'tree-1000-{i}.pt' for i in range(2)]
        return dict(tree=analyze(paths,[t['digest'] for t in a['ranks']],32000,32,a['counts']))
    from joint_compare import ARMS
    result={}
    for arm,a in record['training'].items():
        _,sub,planned,n,reduction=ARMS[arm]
        assert a['planned']==planned and a['updates']==n and a['reduction']==reduction
        folder=root/sub
        if n<planned:
            folder=folder/'half'
        paths=[folder/f'tree-{planned}-{i}.pt' for i in range(2)]
        f=a['forest']
        result[arm]=analyze(paths,f['digests'],n*32,8,f['counts'])
        from split_paths import report as path_report
        result[arm]['paths']=path_report(folder,paths,a)
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(report(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text())),
                     indent=2,allow_nan=False))

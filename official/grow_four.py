"""Count the observed marginal coverage of the third and fourth trajectories at a direct four-way fork."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from fixed_five import TASKS
from grow_family import buckets,WINDOWS
from grow_future import audit
from grow_novel import rows_for
from pool_evidence import inputs
from state_risk import digest,load

WIDTH=4096
FIELDS=['tick','task','age','slot','fan','units_before','score','copy_count']
CHOICES=('original','any_two','original_plus_one','all_four')


def resolve(at,finish,who,moves,events,stop,width=WIDTH):
    """Find all four natural ends by lane. No 1/4 path can participate in another allocation."""
    assert np.issubdtype(at.dtype,np.integer) and np.all((at>=0)&(at<(stop+1)*width))
    assert np.all(np.diff(finish)>0) and finish.shape==who.shape
    assert np.array_equal(np.sort(at[:width]),np.arange(width))
    assert moves.shape[1]==7 and events.shape[1]==8 and np.isfinite(events).all()
    assert np.all((moves[:,1:6]>=0)&(moves[:,1:6]<width))
    assert np.all((moves[:,0]>=8)&(moves[:,0]<stop)&(moves[:,0]%8==0))
    assert np.all(np.diff(moves[:,0])>=0)
    a=events[:,[0,1,2,3,4,5,7]].astype(np.int64)
    assert np.array_equal(a,events[:,[0,1,2,3,4,5,7]])
    tick,task,age,slot,fan,before,extra=a.T
    assert np.isin(fan,[2,4]).all() and np.array_equal(extra,fan-1)
    assert np.isin(before,[6,12]).all() and (before>=fan*3).all()
    assert np.all((age>0)&(age<350)) and np.array_equal(moves[:,0],np.repeat(tick,extra))
    idx=np.cumsum(extra)-extra
    assert np.array_equal(moves[:,1],np.repeat(moves[idx,1],extra))
    take=fan==4
    head=idx[take]
    t=tick[take]
    born=t-age[take]
    lanes=np.column_stack((moves[head,1],moves[head[:,None]+np.arange(3),2])).astype(np.int64)
    assert np.all(np.diff(np.sort(lanes,axis=1),axis=1)>0)
    ordered=at.argsort()
    time=at[ordered]
    assert np.all(np.diff(time)>0)
    start=born*width+lanes[:,0]
    root=ordered[np.searchsorted(time,start)]
    assert np.array_equal(at[root],start) and len(np.unique(root))==len(root)
    # Track each lane from reset to its next reset without assuming a source is equivalent to its copies.
    span=stop+2
    clock=np.sort(at%width*span+at//width)
    point=lanes*span+t[:,None]
    ix=np.searchsorted(clock,point,side='left')
    assert np.all(ix>0)
    prior=clock[ix-1]-lanes*span
    assert (prior>=0).all() and np.array_equal(prior[:,0],born)
    end=np.minimum(np.append(clock,width*span)[ix]-lanes*span,stop+1)
    assert (end>t[:,None]).all()
    # Reconstruct every allocation including the three retained low-risk lanes per copy.
    # Each of the four lanes takes part in exactly one event between its previous reset and its terminal.
    actions=np.column_stack((np.r_[moves[idx,1],moves[:,2:6].ravel()],
                             np.r_[tick,np.repeat(moves[:,0],4)])).astype(np.int64)
    acts=np.sort(actions[:,0]*span+actions[:,1])
    assert (np.diff(acts)>0).all()
    j=np.searchsorted(acts,point)
    assert np.array_equal(acts[j],point)
    assert np.array_equal(np.searchsorted(acts,lanes*span+prior),j)
    assert np.array_equal(np.searchsorted(acts,lanes*span+end),j+1)
    done=end<=stop
    assert (end[done]<=np.broadcast_to(born[:,None]+350,end.shape)[done]).all()
    assert done[born<=stop-350].all()
    last=(end-1)*width+lanes
    failures=np.searchsorted(finish,last)
    mask=(np.append(finish,-1)[failures]==last)&done
    assert np.array_equal(who[failures[mask]],np.broadcast_to(root[:,None],mask.shape)[mask])
    counts=np.bincount(who,minlength=len(at))
    assert np.array_equal(mask.sum(1),counts[root])
    assert len(np.unique(last[done]))==done.sum()
    return dict(t=t,age=age[take],root=root,birth=born,slot=slot[take],task=task[take],end=end,
                failed=mask,matched=failures,score=events[take,6])


def strata(x,cut,stop,safety,weight):
    window=buckets(x['birth'],cut,stop)
    failed=x['failed']
    event=x['matched']
    assert safety.shape==weight.shape
    assert np.all(x['end'][window==0]<=cut)
    # Preserve the boundary counts but discard short-followup births from all informative cells.
    ok=window<3
    length=x['end']-x['t'][:,None]
    early=length<=8
    assert (length>=1).all() and (length[ok]<350).all()
    safe=np.zeros_like(failed)
    mass=np.zeros(failed.shape)
    safe[failed]=safety[event[failed]]
    mass[failed]=weight[event[failed]]
    assert np.array_equal(mass>0,failed)
    assert np.all(~(failed&~safe)|(x['end']==x['birth'][:,None]+350))
    shape=(3,5,2,4)
    index=np.ravel_multi_index((window[ok],x['task'][ok],failed[ok,0].astype(int),failed[ok,1:].sum(1)),shape)
    def group(z=None):
        values=None if z is None else z[ok]
        q=np.bincount(index,weights=values,minlength=int(np.prod(shape))).reshape(shape)
        return q if z is not None and z.dtype.kind=='f' else q.astype(np.int64)
    def rows(z):
        return np.stack((group(z[:,0]),group(z[:,1:].sum(1))),-1)
    risk=x['score'].astype(float)
    assert np.all((risk>=0)&(risk<=1))
    stats=dict(n=group(),steps=rows(length),safety=rows(safe),loss=rows(mass),early=rows(early&failed),
               rapid=group((early&failed).all(1)),risk=group(risk),age=group(x['age']))
    assert stats['n'].sum()==ok.sum() and stats['rapid'].sum()<=stats['n'][:,:,1,3].sum()
    assert np.array_equal(stats['steps'].sum(),length[ok].sum())
    return dict(total=len(ok),cut_edge=int((window==1).sum()),last_edge=int((~ok).sum()),
                open=int((x['end']>stop).any(1).sum()),tables=stats)


def totals(t):
    n=t['n']
    assert n.shape==(2,4)
    f0,fc=np.indices(n.shape)
    k=f0+fc
    hit=k>0
    mixed=hit&(k<4)
    values={}
    for key in CHOICES:
        if key=='original':
            first,rest=1.,0.
            seen,diff=f0,np.zeros_like(k)
        elif key=='original_plus_one':
            first,rest=1.,1/3
            seen=f0+(1-f0)*fc/3
            diff=(f0*(3-fc)+(1-f0)*fc)/3
        elif key=='any_two':
            first,rest=.5,.5
            seen=1-(4-k)*(3-k)/12
            diff=k*(4-k)/6
        else:
            first,rest=1.,1.
            seen,diff=hit,mixed
        def cost(field):
            return float((t[field]*np.array([first,rest])).sum())
        count=float((n*(first*f0+rest*fc)).sum())
        found=float((n*seen).sum())
        distinct=float((n*diff).sum())
        assert count+1.e-8>=found>=distinct and found<=int(n.sum())
        values[key]=dict(fail=count,found=found,mixed=distinct,duplicate=count-found,steps=cost('steps'),
                         safety=cost('safety'),within8=cost('early'))
    all_=values['all_four']
    assert (n*k).sum()==all_['fail'] and all_['duplicate']==(n*np.maximum(k-1,0)).sum()
    assert all_['found']==all_['mixed']+n[1,3] and t['rapid'].sum()<=n[1,3]
    return dict(n=int(n.sum()),all_failed=int(n[1,3]),all_success=int(n[0,0]),
                all_failed_in_8=int(t['rapid'].sum()),loss=float(t['loss'].sum()),choices=values)


def collapse(t):
    def row(i):
        return totals({k:(v[i] if i>=0 else v.sum(0)) for k,v in t.items()})
    return dict(all=row(-1),tasks=[row(i) for i in range(5)])


def present(t):
    return {k:collapse({a:v.sum(0) if i is None else v[i] for a,v in t.items()})
            for i,k in [(None,'complete'),(0,'open'),(1,'edge'),(2,'closed')]}


def run(root,n):
    assert n in (60,7000)
    d,proof=audit('growtree',n)
    tasks,_,p,_=inputs(root)
    batch=rows_for(root,d,p,[68,69])
    cut,stop=d['entropy_on']*32,d['ticks']
    base=root/'target20'/'search'/d['stem']
    ranks=[]
    for j,(r,row) in enumerate(zip(d['ranks'],batch,strict=True)):
        a,b=base/f'pool-{68+j}.pt',base/f'tree-{n}-{j}.pt'
        assert digest(a)==r['tape'] and digest(b)==r['tree']
        raw=load(a)
        assert raw['fields']==['tick','source','dest','keep1','keep2','keep3','draw']
        moves=raw['moves'].numpy().astype(np.int64)
        del raw
        tree=load(b)
        assert tree['fields']==FIELDS and tree['period']==8 and tree['quota']==50
        events=tree['rows'].numpy()
        assert len(moves)==r['branches']['copies'] and len(events)==r['branches']['events']
        x=resolve(row['at'],row['finish'],row['where'],moves,events,stop)
        assert np.array_equal(x['slot'],row['slots'][x['root']])
        assert np.array_equal(x['task'],tasks[x['slot']])
        v=strata(x,cut,stop,row['safety'],row['normalized'])
        assert v['total']==int(tree['counts'][:,2].sum())
        ranks.append(v)
        del tree,x,events,moves
    t={k:ranks[0]['tables'][k]+ranks[1]['tables'][k] for k in ranks[0]['tables']}
    meta={k:[a[k] for a in ranks] for k in ranks[0] if k!='tables'}
    result=present(t)
    assert result['complete']['all']['n']+sum(meta['last_edge'])==sum(meta['total'])
    return dict(updates=n,proof=proof,tasks=list(TASKS),windows=list(WINDOWS),stop=stop,cut=cut,
                meta=meta,columns=['original','three_copies'],tables={k:v.tolist() for k,v in t.items()},results=result)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,separators=(',',':')))

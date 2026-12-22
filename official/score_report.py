"""Independently rebuild every physical lane segment from the sparse fork ledger."""
import numpy as np
import torch
from risk_coverage import FIELDS as COVERAGE
from score_audit import FIELDS,DISCARD,LEAVES,CAPACITY,BUCKET
from score_split import SWEEP,FAN,LIMIT,scales,rule
from blend_starts import BLENDS,bound
from task_capacity import room_by_task


def segments(initial,slot,events,dropped,ends,n,ticks):
    """Starting records and ending records must partition each lane without gaps."""
    tick,lane,root,src_slot,_,_,fan,copies,before=events.T
    key=tick*n+lane
    after=before*fan
    owners=np.repeat(np.arange(len(events)),copies)
    assert np.array_equal(dropped[:,2],lane[owners])
    assert np.array_equal(dropped[:,0]//n,tick[owners])
    a=np.stack((initial,initial,slot,np.ones_like(initial)),1)
    b=np.stack((key,root,src_slot,after),1)
    c=b[owners]
    c[:,0]=dropped[:,0]
    z=ends[:,:4].copy()
    z[:,0]+=n
    f=b.copy()
    f[:,3]=before
    def sort(data):
        k=data[:,0]
        order=np.argsort((k%n)*(ticks+1)+k//n,kind='stable')
        return data[order]
    x=sort(np.concatenate((a,b,c)))
    y=sort(np.concatenate((z,f)))
    assert x.shape==y.shape and np.array_equal(x[:,1:],y[:,1:])
    assert np.array_equal(x[:,0]%n,y[:,0]%n)
    start=x[:,0]//n
    finish=y[:,0]//n
    assert ((start>=0)&(finish>start)&(finish<=ticks)).all()
    assert (finish-start).sum()==n*ticks
    assert np.array_equal(y[finish<ticks,0],x[start>0,0])
    assert np.array_equal(x[start==0,0],np.arange(n))
    assert np.array_equal(y[finish==ticks,0],ticks*n+np.arange(n))
    return start,finish,x[:,1],x[:,2],x[:,3]


def audit_starts(a,cap,cells,ends,discard,n,ticks,final):
    key,root,slot,path,done,failed,safety=ends.T
    assert (np.diff(key)>0).all() and ((key>=0)&(key<n*ticks)).all()
    assert ((root>=0)&(root//n<=key//n)&(key//n-root//n<350)).all()
    assert ((slot>=0)&(slot<len(cells))&(path>=1)&(path<=LIMIT)).all()
    assert ((safety>=0)&(safety<=failed)&(failed<=done)&(done<=1)).all()
    assert ((failed==safety)|(key//n-root//n==349)).all()
    assert (done[key//n<ticks-1]==1).all()
    assert np.array_equal(key[-n:],np.arange(n*(ticks-1),n*ticks))
    assert len(final)==int(done[-n:].sum()) and ((final>=0)&(final<len(cells))).all()
    jobs=np.concatenate((np.arange(n,dtype=np.int32),key[:-n]+n))
    abandoned,unused,_=discard.T
    assert ((unused>=0)&(unused<len(cells))).all()
    assert ((abandoned>=n)&(abandoned<n*ticks)).all()
    assert np.array_equal(np.sort(abandoned),np.unique(abandoned))
    ids=np.searchsorted(jobs,abandoned)
    assert (ids<len(jobs)).all() and np.array_equal(jobs[ids],abandoned)
    keep=np.ones(len(jobs),bool)
    keep[ids]=False
    initial=jobs[keep]
    first=np.searchsorted(initial,root)
    assert (first<len(initial)).all() and np.array_equal(initial[first],root)
    leaves=np.bincount(first,minlength=len(initial))
    assert ((leaves>=1)&(leaves<=LIMIT)).all()
    per_root=np.bincount(first,weights=1./path,minlength=len(initial))
    np.testing.assert_allclose(per_root,1.,rtol=0,atol=1e-12)
    actual=np.empty(len(initial),np.int32)
    actual[first]=slot
    assert np.array_equal(actual[first],slot) and np.array_equal(actual[:n],a['first'].numpy())
    full=np.empty(len(jobs),np.int32)
    full[ids]=unused
    full[keep]=actual
    all_slots=np.concatenate((full,final))
    assert np.array_equal(np.bincount(all_slots,minlength=len(cells)),a['draws'].numpy())
    def grouped(index,v):
        return np.bincount(index//n*5+cells[v]%5,minlength=ticks*5).reshape(ticks,5)
    assert np.array_equal(grouped(jobs,full),cap[:,:,0])
    assert np.array_equal(grouped(abandoned,unused),cap[:,:,2])
    return initial,actual,leaves


def audit_events(d,cells,cap,events,discard,n,ticks):
    tick,lane,root,slot,request,eligible,fan,copies,before=events.T
    score=d['rows'][:,-1].numpy()
    assert len(events)>0 and (np.diff(tick)>=0).all()
    assert ((tick>0)&(tick<ticks)&(lane>=0)&(lane<n)&(root>=0)).all()
    assert ((tick>root//n)&(tick-root//n<350)&(slot>=0)&(slot<len(cells))).all()
    assert ((score>=0)&(score<=1)&(before>=1)&(before*fan<=LIMIT)).all()
    assert ((fan>=2)&(fan<=eligible)&(fan==copies+1)&(request<=FAN)).all()
    t=cells[slot]%5
    cut=np.array(scales())[t]
    divisor,damp=rule(d.get('method','score'))
    adjusted=score/before if damp else score
    required=1+((adjusted[:,None]/(np.arange(1,FAN)+.5))>=cut[:,None]).sum(1)
    assert np.array_equal(required,request) and np.array_equal(eligible,np.minimum(request,LIMIT//before))
    assert np.array_equal(np.repeat(t,copies),cells[discard[:,1]]%5)
    wanted=np.bincount(5*tick+t,weights=copies,minlength=ticks*5).reshape(ticks,5)
    assert np.array_equal(wanted,cap[:,:,2])
    counts=d['requests'].numpy()
    assert counts.shape==(2,5,FAN) and (counts>=0).all() and (cap>=0).all()
    assert (counts.sum(2)[0]==counts.sum(2)[1]).all()
    assert counts[0].sum()==n*ticks-cap[:,:,0].sum()
    assert np.array_equal(counts[1]@np.arange(FAN),cap[:,:,1].sum(0))
    room=room_by_task(cap[:,:,0],divisor)
    assert np.array_equal(cap[:,:,2],np.minimum(cap[:,:,1],room))
    assert cap[0,:,0].sum()==n and cap[0,:,1:].sum()==0
    assert (counts[0].cumsum(1)<=counts[1].cumsum(1)).all()
    granted=np.bincount(fan,minlength=FAN+1)[1:]
    granted[0]=counts[0].sum()-len(fan)
    assert (granted.cumsum()>=counts[1].sum(0).cumsum()).all()
    return dict(events=len(fan),repeated=int((before>1).sum()),copies=int(copies.sum()),
                cuts=0,prefix_copies=int(copies[tick%32!=0].sum()),
                boundary_copies=int(copies[tick%32==0].sum()),max_path=int((fan*before).max()),
                max_fan=int(fan.max()),requested_fan=counts[0].sum(0).tolist(),
                eligible_fan=counts[1].sum(0).tolist(),issued_fan=granted.tolist(),
                capacity=int(room[1:].sum()),mean_score=float(score.mean()),
                by_task=cap.sum(0).tolist())


def audit_usage(data,d,cap,cells,ends,times,n,ticks,clock=None):
    start,stop,root,slot,path=times
    steps=stop-start
    def weight(root,slot,path):
        first=root//n
        t=cells[slot]%5
        fresh=cap[first,t,0]
        retained=fresh-cap[first,t,2]
        assert (retained>0).all()
        w=(fresh/retained).astype(np.float32)/path.astype(np.float32)
        if clock is not None:
            from blend_report import issue_weight
            w*=issue_weight(clock,first,slot)
        return w
    w=weight(root,slot,path)
    # Reconstruct the lane mass at *every* step without dense trajectory storage.
    diff=np.bincount(start,weights=w,minlength=ticks+1)-np.bincount(stop,weights=w,minlength=ticks+1)
    mass=diff.cumsum()[:-1]
    if clock is None:
        assert ((w>=1/LIMIT)&(w<=2.)).all()
    else:
        assert ((w>0)&(w<=bound(d['method'])+1.e-6)).all()
    np.testing.assert_allclose(mass,d['mass'].numpy(),atol=1e-7,rtol=1e-9)
    v=data['slots']['counts'].numpy()
    role=(path==1).astype(int)
    total=len(cells)
    observed=np.bincount(role*total+slot,weights=steps,minlength=3*total)
    assert np.array_equal(observed,v[:,:,0].ravel()) and not v[2].any()
    key,root,slot,path,done,failed,unsafe=ends.T
    w=weight(root,slot,path)
    group=(path==1).astype(int)*total+slot
    for j,x in enumerate((done,failed,unsafe),1):
        assert np.array_equal(np.bincount(group,weights=x,minlength=3*total),v[:,:,j].ravel())
    bucket=np.stack([v[:2,cells%5==i,:4].sum(1) for i in range(5)],1)
    assert np.array_equal(bucket,d['bucket'].numpy())
    terminal=failed==1
    expected=np.stack((key,root,slot,unsafe,w),1)[terminal]
    return mass,bucket,expected


def verify(rank,a,d,coverage,n,method='score'):
    assert d.get('method','score')==method
    rule(method)
    ticks=a['ticks']
    assert d['ticks']==ticks and d['rank']==rank and d['scale_sha']==SWEEP
    assert d['scales'].tolist()==scales()
    for k,v in [('fields',FIELDS),('leaf_fields',LEAVES),('discard_fields',DISCARD),
                ('capacity_fields',CAPACITY),('bucket_fields',BUCKET)]:
        assert d[k]==list(v)
    cells=a['slots']['cells'].numpy()
    cap=d['capacity'].numpy()
    assert cap.shape==(ticks,5,3)
    assert d['rows'].dtype==torch.float64 and d['rows'].shape[1]==len(FIELDS)
    assert d['ends'].dtype==d['discarded'].dtype==torch.int32
    events=d['rows'][:,:-1].numpy()
    assert np.isfinite(events).all() and (events%1==0).all()
    events=events.astype(np.int32)
    ends=d['ends'].numpy()
    dropped=d['discarded'].numpy()
    initial,slots,leaves=audit_starts(a,cap,cells,ends,dropped,n,ticks,d['tail'].numpy())
    info=audit_events(d,cells,cap,events,dropped,n,ticks)
    times=segments(initial,slots,events,dropped,ends,n,ticks)
    from score_priority import replay
    replay(d,times,cells,cap,events,dropped,n,ticks)
    clock=None
    if method in BLENDS:
        from blend_report import check
        clock=check(cells,method,a,d,n,ticks,initial,slots)
        info['history']=clock[0]
    mass,bucket,expected=audit_usage(a,d,cap,cells,ends,times,n,ticks,clock)
    assert coverage['fields']==list(COVERAGE) and coverage['loss']
    assert coverage['ticks']==ticks and coverage['n']==n
    step=coverage['step_draws'].numpy()
    assert step.shape==(ticks//32,3) and (step[:,1]==n*32).all()
    rows=coverage['rows'].numpy().copy()
    assert np.isfinite(rows).all() and rows.shape==(len(expected),7)
    assert np.array_equal(rows[:,:4],expected[:,:4])
    np.testing.assert_allclose(rows[:,4],expected[:,4],rtol=2e-7,atol=0)
    scale=n*32/mass.reshape(-1,32).sum(1)
    np.testing.assert_allclose(rows[:,5],rows[:,4]*scale[rows[:,0].astype(int)//(n*32)],rtol=2e-9,atol=0)
    assert (rows[:,6]>=0).all() and (np.abs(rows[:,6]-rows[:,5])<1+1e-9).all()
    assert int(a['draws'].sum())==len(initial)+len(dropped)+len(d['tail'])
    from score_distance import timing
    info['last_split']=timing(times,rows,n,ticks)
    info.update(starts=len(initial),final_unused=len(d['tail']),unique_failure_starts=len(np.unique(rows[:,1])),
                leaves_per_start=np.bincount(leaves,minlength=LIMIT+1)[1:].tolist(),
                min_failure_weight=float(rows[:,4].min()) if len(rows) else None,
                max_failure_weight=float(rows[:,4].max()) if len(rows) else None)
    rows[:,1]+=rank*(ticks+1)*n
    rows[:,2]+=rank*len(cells)
    return info,bucket,rows

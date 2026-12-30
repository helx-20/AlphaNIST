"""Verify unequal inclusion, selected failure roots and physical reset histories on CPU."""
from pathlib import Path
import numpy as np
import torch
from risk_coverage import FIELDS
from tree_slots import SLOT_FIELDS
from global_replay import table,WIDTH,SIZE
from hashlib import sha256
from wpick_state import valid_sha


def verify_step(row,method,rank,u,n=4096):
    assert row['step']==u and method=='focus' and rank in (0,1) and 1<=u<=2000
    ids=row['ids'].numpy()
    aux=row['aux'].numpy()
    q=row['pi'].numpy()
    assert ids.shape==(n,) and ids.dtype==np.int32 and len(np.unique(ids))==n
    assert 0<=ids.min()<=ids.max()<4*n and q.shape==(4*n,) and q.dtype==np.float64
    assert aux.shape==(4*n,4) and aux.dtype==np.float64 and np.isfinite(aux).all()
    w,s,t,mx=aux.T
    assert np.all((mx>0)&(mx<2.79)&(w>=mx)&(w<=mx*(32+1e-10)))
    assert np.all(s*s<=32*t+1.e-11*np.maximum(1.,32*t))
    floor=np.maximum(.125,mx/11.16)
    assert np.all((floor<=q)&(q<=1.)) and abs(q.sum()-n)<1.e-8
    mu=s.mean()/32
    sq=t-2*mu*s+32*mu**2
    assert sq.min()>0
    score=w*np.sqrt(sq)/32
    interior=(q>floor)&(q<1.)
    if interior.any():
        lam=np.median(q[interior]/score[interior])
    else:
        lam=np.max(1./score[q==1.])
    np.testing.assert_allclose(np.clip(score*lam,floor,1.),q,atol=3.e-14,rtol=3.e-13)
    # Independent implementation: count integer crossings in each (permuted) interval.
    rng=np.random.default_rng([118840,u,rank])
    perm=rng.permutation(4*n)
    offset=float(rng.random())
    assert offset==row['offset']
    x=np.cumsum(q[perm],dtype=np.float64)
    x[-1]=n
    visit=np.diff(np.ceil(np.r_[0.,x]-offset))
    assert np.isin(visit,[0.,1.]).all()
    np.testing.assert_array_equal(perm[visit==1],ids)
    g=np.ones(4*n,dtype=np.int8)
    g[ids]=0
    groups=row['groups'].numpy()
    assert groups.shape==(2,2,5) and groups.dtype==np.int64 and (groups>=0).all()
    assert np.array_equal(groups.sum((1,2)),[n*32,n*96])
    assert valid_sha(row['fixed']) and np.isfinite([row[k] for k in ('avg','sd','mass','weight','original','square','maximum')]).all()
    assert min(row[k] for k in ('sd','mass','weight','original','square','maximum'))>0 and row['maximum']<2.8
    if u==1 or u%100==0:
        assert all(valid_sha(row[k]) for k in ('proof','used'))
    return g.reshape(4,n).repeat(32,axis=0),groups


def correct(row,z,n):
    assert z.dtype==np.float32 and z.shape==(128,n)
    raw=z.reshape(4,32,n).transpose(0,2,1).reshape(4*n,32)
    ids=row['ids'].numpy()
    q=row['pi'].numpy()
    aux=row['aux'].numpy()
    np.testing.assert_array_equal(raw.sum(1,dtype=np.float64),aux[:,0])
    np.testing.assert_array_equal(raw.max(1),aux[:,3])
    np.testing.assert_allclose([z.mean(dtype=np.float64),aux[ids,0].sum()],[row['mass'],row['original']],rtol=1.e-12)
    # Preserve the single final binary32 conversion used at the learner boundary.
    w=(z.reshape(4,32,n).astype(np.float64)*(.25/q).reshape(4,1,n)).astype(np.float32).reshape(128,n)
    picked=w.reshape(4,32,n).transpose(0,2,1).reshape(4*n,32)[ids].T
    assert sha256(picked.tobytes()).hexdigest()==row['fixed']
    check=picked.astype(np.float64)
    np.testing.assert_allclose([check.sum(),(check*check).sum(),check.max()],
                               [row['weight'],row['square'],row['maximum']],rtol=1.e-12)
    return w


def physical(prev,at,label,t,n):
    num=128*n
    # Indices of the latest reset within the block, or the preceding block for each lane.
    loc=np.full(num,-1,dtype=np.int64)
    loc[at-t*n]=np.arange(len(at))
    loc=loc.reshape(128,n)
    fill=np.maximum.accumulate(loc,axis=0)
    root=np.append(at,0)[fill]
    slot=np.append(label,0)[fill]
    stale=fill<0
    root=np.where(stale,prev[0],root)
    slot=np.where(stale,prev[1],slot)
    assert (root>=0).all() and (slot>=0).all()
    return root,slot


def replay(d,tape,bill,book,risk,series):
    seed=d['seed']
    rank=seed-80
    n=WIDTH
    steps=d['ticks']
    assert n==4096 and steps%128==0
    updates=steps//128
    assert book['ticks']==steps and book['updates']==updates==len(book['rows']) and rank==book['rank']
    assert d['mode']=='control' and tape['seed']==seed and tape['bank']==d['bank']
    trace=tape['trace'].numpy()
    assert trace.shape==(steps,6) and np.isfinite(trace).all()
    assert bill['n']==n and bill['ticks']==steps and bill['loss']
    assert bill['fields']==list(FIELDS) and d['slots']['fields']==list(SLOT_FIELDS)
    pos=bill['step_draws'].numpy()
    assert pos.shape==(updates,3) and (pos[:,1]==n*32).all()
    views=d['slots']['counts'].numpy()
    assert views.shape==(3,SIZE,len(SLOT_FIELDS)) and (views>=0).all() and not views[[0,2]].any()
    tasks=d['slots']['cells'].numpy()%5
    at,labels,cut,weight=table(tasks,risk,d,series)
    assert np.all(np.diff(at//n)>=0)
    fail=bill['rows'].numpy()
    assert fail.ndim==2 and fail.shape[1]==7 and np.isfinite(fail).all()
    fail=fail[fail[:,0].argsort()]
    index,roots,slots,safety,w,scaled,mult=fail.T
    assert (np.diff(index)>0).all() and np.isin(safety,[0,1]).all()
    assert np.equal(fail[:,[0,1,2,3,6]]%1,0).all() and (mult>=0).all() and (abs(mult-scaled)<1+1.e-8).all()
    assert index.min()>=0 and index.max()<n*steps and len(np.unique(roots))==len(index)
    end=np.searchsorted(index,np.arange(updates+1)*128*n)
    denom=np.empty(updates)
    lanes=np.arange(1,n+1)
    counts=np.zeros((SIZE,4),np.int64)
    allgroups=[]
    used=[]
    carried=(np.full(n,-1),np.full(n,-1))
    frames=series['meta'][rank]
    cursors=np.zeros(len(frames),np.int64)
    selected=0
    for j,row in enumerate(book['rows']):
        t=j*128
        s=slice(cut[t],cut[t+128])
        a,b=physical(carried,at[s],labels[s],t,n)
        carried=(a[-1].copy(),b[-1].copy())
        age=np.arange(t,t+128)[:,None]-a//n
        assert 0<=age.min()<=age.max()<350
        group,by=verify_step(row,book['method'],rank,j+1,n)
        if updates==36:
            assert all(valid_sha(row[k]) for k in ('proof','used'))
        pick=0
        take=group==pick
        assert take.sum()==n*32
        assert np.array_equal(np.bincount((5*group+tasks[b]).ravel(),minlength=10).reshape(2,5),by.sum(1))
        allgroups.append(by.sum(0))
        used.append(by[pick])
        z=weight[np.searchsorted(series['ends'],a//n,side='left'),b]
        v=z.astype(np.float64)
        r=trace[t:t+128]
        for i,k in enumerate([b,a,None,age]):
            assert np.array_equal(k@lanes,r[:,i]) if k is not None else (r[:,i]==lanes.sum()*12).all()
        np.testing.assert_allclose(r[:,4:],np.stack([v.sum(1),(v*v).sum(1)],1),rtol=1.e-11,atol=1.e-10)
        fixed=correct(row,z,n)
        denom[j]=fixed[take].sum(dtype=np.float64)
        np.testing.assert_allclose([denom[j],v.mean()],[row['weight'],row['mass']],rtol=1.e-11)
        counts[:,0]+=np.bincount(b.ravel(),minlength=SIZE)
        done=np.sort(at[cut[t+1]:cut[t+129]]-n*(t+1))
        counts[:,1]+=np.bincount(b.ravel()[done],minlength=SIZE)
        piece=slice(end[j],end[j+1])
        ix=index[piece].astype(np.int64)-n*t
        assert np.isin(ix,done).all() and take.ravel()[ix].all()
        assert np.array_equal(a.ravel()[ix],roots[piece]) and np.array_equal(b.ravel()[ix],slots[piece])
        assert np.array_equal(w[piece],fixed.ravel()[ix]) and (age.ravel()[ix][safety[piece]==0]==349).all()
        assert np.array_equal(np.bincount(tasks[b.ravel()[ix]],minlength=5),by[pick,1])
        np.add.at(counts[:,2],b.ravel()[ix],1)
        np.add.at(counts[:,3],b.ravel()[ix],safety[piece].astype(int))
        for i,c in enumerate(series['cohorts']):
            if t+128<=c.start or t>=c.at:
                continue
            born=a.ravel()[done]//n
            dx=done[(born>=c.start)&(born<c.stop)]
            k=cursors[i]
            m=frames[i][k:k+len(dx)]
            np.testing.assert_array_equal(m[:,[0,1,2,3,6,7,8]],np.stack([dx+t*n,a.ravel()[dx],
                b.ravel()[dx],1+age.ravel()[dx],z.ravel()[dx].view(np.int32),tasks[b.ravel()[dx]],
                np.full(len(dx),12)],axis=1))
            q=take.ravel()[dx]
            recorded=np.zeros(n*128,np.int8)
            recorded[ix]=2-safety[piece].astype(int)
            assert np.array_equal(m[q,5],recorded[dx[q]])
            selected+=int(q.sum())
            cursors[i]+=len(dx)
    assert np.array_equal(cursors,[len(x) for x in frames])
    np.testing.assert_array_equal(counts[:,:2],views[1,:,:2])
    assert (counts[:,2:]<=views[1,:,2:4]).all() and (counts[:,2]-counts[:,3]<=views[1,:,2]-views[1,:,3]).all()
    np.testing.assert_allclose(scaled,w*(32*n/denom[index.astype(np.int64)//(128*n)]),rtol=1.e-11,atol=1.e-12)
    full=np.stack([views[1,tasks==k,:4].sum(0) for k in range(5)])
    selected_steps=np.array(used)
    totals=np.sum(allgroups,axis=0)
    np.testing.assert_array_equal(totals.sum(0),full[:,0])
    np.testing.assert_array_equal(totals[1],full[:,2])
    assert selected_steps.sum()==updates*32*n and selected_steps[:,1].sum()==len(fail)
    return dict(steps=int(steps*n),by_task=full.tolist(),selected=int(selected_steps.sum()),
                selected_by_task=selected_steps.sum(0).tolist(),selected_failures=len(fail),safety=int(safety.sum()),
                selected_fit_labels=selected,checked_fit_roots=int(cursors.sum()),
                unique_failed_slots=len(np.unique(slots)),initial_pool=book['rows'][0]['proof'],
                initial_selected=book['rows'][0]['used'],q_min=min(float(x['pi'].min()) for x in book['rows']),
                q_max=max(float(x['pi'].max()) for x in book['rows']),
                max_weight=max(x['maximum'] for x in book['rows']),
                weight=sum(x['weight'] for x in book['rows']),
                original_weight=sum(x['original'] for x in book['rows']),
                pool_weight=sum(x['mass']*128*n for x in book['rows']),
                selected_failure_weight=float(w.sum()),selected_failure_normalized=float(scaled.sum()),
                mean_ess=float(np.mean([x['weight']**2/x['square'] for x in book['rows']]))),selected_steps

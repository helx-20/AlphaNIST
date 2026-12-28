"""Verify equal inclusion, selected failure roots and physical reset histories on CPU."""
from pathlib import Path
import numpy as np
import torch
from risk_coverage import FIELDS
from tree_slots import SLOT_FIELDS
from global_replay import table,WIDTH,SIZE
from packet_rollout import local,number
from packet_state import valid_sha,METHODS


def verify_step(row,method,rank,u,n=4096):
    assert row['step']==u and row['which']==number(u) and row['seed']==local(u,rank)
    order=row['orders'].numpy()
    assert order.shape==(4,n) and np.array_equal(np.sort(order.ravel()),np.arange(4*n))
    if method=='shuffle':
        assert np.array_equal(order.ravel(),np.random.default_rng(local(u,rank)+10).permutation(4*n))
    else:
        assert method=='balance'
    groups=row['groups'].numpy()
    assert groups.shape==(4,2,5) and groups.dtype==np.int64
    assert (groups>=0).all() and (groups.sum((1,2))==n*32).all()
    assert len(row['error'])==4 and np.isfinite(row['error']).all() and 0<=min(row['error'])<=max(row['error'])<.001
    assert np.isfinite([row[k] for k in ('avg','sd','mass','weight')]).all() and min(row[k] for k in ('sd','mass','weight'))>0
    assert set(row['scores'])=={'time','balance','shuffle'} and row['dim']>0
    scores=np.array(list(row['scores'].values()))
    assert scores.shape==(3,2) and np.isfinite(scores).all() and scores.min()>=0
    if u<=1 or u%100==0:
        assert all(valid_sha(row[k]) for k in ('proof','used'))
    g=np.empty(4*n,np.int8)
    g[order]=np.arange(4)[:,None]
    return g.reshape(4,n).repeat(32,axis=0),groups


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
        pick=row['which']
        take=group==pick
        assert take.sum()==n*32
        assert np.array_equal(np.bincount((5*group+tasks[b]).ravel(),minlength=20).reshape(4,5),by.sum(1))
        allgroups.append(by.sum(0))
        used.append(by[pick])
        z=weight[np.searchsorted(series['ends'],a//n,side='left'),b]
        v=z.astype(np.float64)
        r=trace[t:t+128]
        for i,k in enumerate([b,a,None,age]):
            assert np.array_equal(k@lanes,r[:,i]) if k is not None else (r[:,i]==lanes.sum()*12).all()
        np.testing.assert_allclose(r[:,4:],np.stack([v.sum(1),(v*v).sum(1)],1),rtol=1.e-11,atol=1.e-10)
        denom[j]=v[take].sum()
        np.testing.assert_allclose([denom[j],v.mean()],[row['weight'],row['mass']],rtol=1.e-11)
        counts[:,0]+=np.bincount(b.ravel(),minlength=SIZE)
        done=np.sort(at[cut[t+1]:cut[t+129]]-n*(t+1))
        counts[:,1]+=np.bincount(b.ravel()[done],minlength=SIZE)
        piece=slice(end[j],end[j+1])
        ix=index[piece].astype(np.int64)-n*t
        assert np.isin(ix,done).all() and take.ravel()[ix].all()
        assert np.array_equal(a.ravel()[ix],roots[piece]) and np.array_equal(b.ravel()[ix],slots[piece])
        assert np.array_equal(w[piece],v.ravel()[ix]) and (age.ravel()[ix][safety[piece]==0]==349).all()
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
                initial_selected=book['rows'][0]['used'],pick_counts=np.bincount([x['which'] for x in book['rows']],minlength=4).tolist(),
                worst_projection=max(max(x['error']) for x in book['rows'])),selected_steps

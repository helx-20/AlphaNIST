"""Compute per-episode force timings. No treatment of a partial trajectory as a success."""
import numpy as np


def durations(hit,starts,ends):
    """Maximum run in solver ticks, including runs continuing across command boundaries."""
    assert hit.ndim==1 and hit.dtype==bool and len(starts)==len(ends)
    assert starts[0]==0 and ends[-1]==len(hit) and np.all(ends>starts)
    assert np.array_equal(starts[1:],ends[:-1])
    loc=np.flatnonzero(hit)
    maxrun=np.zeros(len(ends),np.int64)
    if not loc.size:
        return maxrun
    ep=np.searchsorted(ends,loc,side='right')
    head=np.r_[True,(np.diff(loc)!=1)|(np.diff(ep)!=0)]
    lengths=np.diff(np.r_[np.flatnonzero(head),len(loc)])
    np.maximum.at(maxrun,ep[head],lengths)
    return maxrun


def profile(z,n,last,force):
    assert z.shape==(n.sum(),32) and z.dtype==np.float32 and np.isfinite(z).all() and (z>=0).all()
    assert n.ndim==1 and n.dtype.kind in 'iu' and n.min()>0
    assert last.shape==(len(z),) and force.shape==n.shape and force.dtype==bool
    final=z[:,-1]
    np.testing.assert_allclose(last,final,atol=.002,rtol=2.e-5)
    np.testing.assert_array_equal(last>50,final>50)
    end=np.cumsum(n)
    start=end-n
    np.testing.assert_array_equal(force,final[end-1]>50)
    assert (final>50).sum()==force.sum()
    def previous(v):
        old=v.copy()
        old[end-1]=0
        return np.maximum.reduceat(old,start)
    # Preserve observed force at original control timestamps for the 5 N grouping.
    peak=np.max(z,axis=1)
    allmax=np.maximum.reduceat(peak,start)
    early=previous(peak)
    prelast=previous(last)
    phases=np.maximum.reduceat(z,start,axis=0)
    internal=np.amax(phases[:,:-1],axis=1)
    hits=z>50
    count=np.add.reduceat(hits.sum(1),start)
    run=durations(hits.ravel(),start*32,end*32)
    assert np.all(count>=run) and np.array_equal(count>0,allmax>50)
    assert np.array_equal(phases[:,-1]>50,force) and np.all(early[n==1]==0)
    assert np.array_equal(run>0,allmax>50)
    first=np.minimum.reduceat(np.where(hits.any(1),np.arange(len(z)),len(z)),start)
    dt=np.where(first<len(z),end-1-first,-1)
    assert np.array_equal(dt>0,early>50)
    assert np.array_equal(dt>=0,allmax>50)
    return dict(peak=allmax,inside=internal,before=early,signal=prelast,ticks=count,run=run,
                phases=phases>50,lead=dt,frames=n,first=(first==start),last_inner=z[end-1,:-1].max(1),
                delta=np.maximum.reduceat(np.abs(last-final),start))


def group(p,w):
    n=int(w.sum())
    ep=p['peak'][w]
    run=p['run'][w]
    c=p['ticks'][w]
    h=p['phases'][w]
    lead=p['lead'][w]
    early=p['before'][w]>50
    notice=p['signal'][w]>5
    box=np.bincount(2*notice+early,minlength=4)
    # Row order 00, 01, 10, 11: old endpoint >5 N, old substep >50 N.
    same=h[:,[7,15,23,31]].astype('int64')@np.array([8,4,2,1])
    return dict(n=n,frames=int(p['frames'][w].sum()),peak=[int((ep>x).sum()) for x in (50,70,100,150,200)],
                internal=int((p['inside'][w]>50).sum()),ticks=int((c>0).sum()),once=int((c==1).sum()),
                run=[int((run>=k).sum()) for k in (1,2,4,8,16,32)],phases=h.sum(0).tolist(),
                mask=np.bincount(same,minlength=16).tolist(),before=box.tolist(),
                next=[int((lead>=i).sum()) for i in (0,1,2,4,8)],
                started=int(p['first'][w].sum()),final_inside=int((p['last_inner'][w]>50).sum()),
                maxdelta=float(p['delta'][w].max(initial=0.)))


def totals(p):
    codes=p['code']
    groups={}
    for k in (-1,0,1,2,3,4):
        sel=np.ones(len(codes),bool) if k<0 else p['task']==k
        groups[str(k)]={name:group(p,sel&flag) for name,flag in
            [('all',sel),('success',codes==0),('force',codes==1),('other',codes>1)]}
    return groups

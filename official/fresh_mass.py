"""Standardize fresh starts by the draw law and the pre-draw availability of a checkpoint."""
import numpy as np

GROUP=('clean','mixed0','extra1','extra23','extra4plus','failed')
KIND=('success','safety8','safety32','safety_later','timeout')
STAT=('draws','fresh','errors','mass','mass2','bad2',*KIND)


def partition(n,f,m):
    assert n.shape==f.shape==m.shape and n.ndim==1
    assert all(v.dtype.kind in 'iu' for v in (n,f,m))
    assert (n>=2).all() and ((f>=0)&(f<=n)&(m>=1)).all()
    assert (m[(f==0)|(f==n)]==1).all()
    return np.select([f==0,f==n,m==1,m==2,m<=4],[0,5,1,2,3],4).astype(np.int64)


def check_law(t,slot,q,per,offset,cut,ticks):
    assert ticks==2*cut and list(offset)==[int(np.searchsorted(t,cut,'right')),len(t)]
    assert 0<offset[0]<offset[1] and t.max()<=ticks and t.min()>=0
    assert t.dtype.kind in 'iu' and slot.dtype.kind in 'iu'
    assert not (t[1:]<t[:-1]).any() and slot.shape==t.shape
    assert q.shape==per.shape and q.ndim==2 and q.shape[0]==3
    assert q.dtype==np.float64 and np.isfinite(q).all() and (q>0).all()
    np.testing.assert_allclose(q.sum(1),1.,atol=1e-12,rtol=0)
    assert (slot>=0).all() and (slot<q.shape[1]).all()
    for i,(a,b) in enumerate(zip([0,*offset],[*offset,len(t)],strict=True)):
        assert np.array_equal(per[i],np.bincount(slot[a:b],minlength=q.shape[1]))


def offered(reset,z,width,ticks):
    """Map reconstructed eligible offers to draws, preserving simultaneous repeated slots."""
    when=reset[:,0]//width
    n=np.searchsorted(when,ticks-350,'right')
    ix=z['slot'][z['id']].astype(np.int64)
    k=z['draw'].astype(np.int64)+ix*(ticks+1)
    old=when[:n]+reset[:n,1].astype(np.int64)*(ticks+1)
    idx=np.flatnonzero(np.isin(old,np.unique(k),kind='sort'))
    assert np.array_equal(k,old[idx])
    assert np.array_equal(z['draw'],when[idx]) and np.array_equal(ix,reset[idx,1])
    return idx


def sample(p,q,t,slot,available,replay,cut):
    assert (t>=0).all() and (t<=2*cut).all() and slot.shape==t.shape==available.shape==replay.shape
    assert available.dtype==bool and replay.dtype==bool and not (replay&~available).any()
    assert p.ndim==1 and q.shape[1]==len(p) and q.shape[0]>=2
    assert (slot>=0).all() and (slot<len(p)).all()
    base=p[slot]/q[(t>cut).astype(np.int8),slot]
    assert (base>0).all() and np.isfinite(base).all()
    w=base*(available.astype(np.int8)+1)
    w[replay]=0
    return w


def classes(safety,steps):
    assert safety.shape==steps.shape and np.isin(safety,[0,1]).all()
    assert np.all((steps>=1)&(steps<=350))
    assert np.all((safety==1)|(steps==350))
    return np.where(safety==0,4,1+(steps>8).astype(np.int8)+(steps>32)).astype(np.int8)


def unit(index,kinds,w,num):
    assert index.shape==kinds.shape==w.shape
    assert 0<=index.min() and index.max()<num and np.isin(kinds,range(5)).all()
    assert np.isfinite(w).all() and (w>=0).all()
    def total(x):
        return np.bincount(index,weights=x,minlength=num)
    a=np.bincount(index*5+kinds,weights=w,minlength=5*num).reshape(num,5)
    fresh=w>0
    fail=kinds>0
    fields=[total(None),total(fresh),total(fresh&fail),total(w),total(w*w),total((w*w)*fail)]
    out=np.column_stack([*fields,a])
    assert out.shape==(num,len(STAT)) and np.all(out[:,0]>=out[:,1]) and out[:,1].sum()==int(fresh.sum())
    np.testing.assert_allclose(out[:,3],a.sum(1),rtol=2e-10,atol=1e-13)
    return out


def table(task,history,slot,t,kinds,w,all_at,cut):
    # Accumulate w/n_t and w, divided afterwards by the count of ticks and offers.
    assert np.all((task>=0)&(task<5)) and np.all((history>=0)&(history<6))
    assert (all_at>0).all() and len(all_at)==2*cut-349
    assert (t>=0).all() and t.max()<len(all_at) and (slot>=0).all() and slot.max()<len(task)
    idx=(t>cut).astype(np.int64)*30+task[slot]*6+history[slot]
    a=unit(idx,kinds,w,60)
    b=unit(idx,kinds,w/all_at[t],60)
    assert np.array_equal(a[:,:3],b[:,:3])
    return np.stack([a,b]).reshape(2,2,5,6,len(STAT))

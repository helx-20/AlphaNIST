"""Sharp marginal bounds given exact within-slot contact counts, one objective at a time."""
import numpy as np

NAMES=('actual','fresh','excess','from_restart')
UNITS=('draw','tick')
CLOCK=('first','two_five','later')


def endpoints(group,k,w,cell,ncell):
    """Assign exactly k contacts per group. Allow signed coefficients including zeros."""
    assert group.ndim==w.ndim==k.ndim==cell.ndim==1 and w.shape==group.shape
    assert group.dtype.kind in 'ui' and k.dtype.kind in 'ui' and cell.dtype.kind in 'ui'
    assert cell.shape==k.shape and np.isfinite(w).all() and np.all(cell<ncell) and np.all(cell>=0)
    assert (group>=0).all() and (group<len(k)).all()
    size=np.bincount(group,minlength=len(k))
    assert (k>=0).all() and (k<=size).all()
    order=np.lexsort((w,group))
    g=group[order]
    offset=np.arange(len(order))-(np.cumsum(size)-size)[g]
    assert (offset>=0).all() and (offset<size[g]).all()
    low=offset<k[g]
    high=offset>=size[g]-k[g]
    out=[]
    for keep in (low,high):
        i=order[keep]
        assert np.array_equal(np.bincount(group[i],minlength=len(k)),k)
        out.append(np.bincount(cell[group[i]],weights=w[i],minlength=ncell))
    assert np.all(out[0]<=out[1]+1.e-9)
    return np.stack(out,axis=-1)


def partition(slots,safety,steps,ledger,task):
    """The row clock counts actual actions after reset, including when a snapshot was read."""
    n=len(task)
    assert ledger.shape==(n,8) and ledger.dtype.kind=='i' and ledger.min()>=0
    assert slots.shape==safety.shape==steps.shape and (steps>0).all() and (steps<=350).all()
    assert np.isin(task,range(5)).all() and np.isin(safety,[0,1]).all()
    assert slots.min()>=0 and slots.max()<n
    _,done,failed,unsafe,contact,first,early,bad5=ledger.T
    assert np.all(done>=failed) and np.all(failed>=unsafe) and np.all(unsafe>=contact)
    np.testing.assert_array_equal(np.bincount(slots,minlength=n),failed)
    np.testing.assert_array_equal(np.bincount(slots[steps<=5],minlength=n),bad5)
    use=safety==1
    clock=(steps>1).astype(np.int64)+(steps>5)
    group=(slots*3+clock)[use]
    size=np.bincount(group,minlength=3*n).reshape(n,3)
    np.testing.assert_array_equal(size.sum(1),unsafe)
    counts=np.stack([first,early-first,contact-early],1).astype(np.int64)
    assert (counts>=0).all() and (size>=counts).all()
    cell=(3*task[:,None]+np.arange(3)).ravel()
    return group,counts.ravel(),cell,size.ravel()


def measure(data,ledger,task,anchor,w,count,totals):
    """Keep failures from late starts in all contact cells with coefficient zero where needed."""
    slot,safety,length=(data[k] for k in ('slot','safety','length'))
    group,k,cell,n=partition(slot,safety,length,ledger,task)
    mask=safety==1
    assert np.all(anchor>=0) and np.isfinite(w).all() and np.all(w>=0)
    np.testing.assert_array_equal(anchor>0,w==0)
    assert mask.shape==anchor.shape==w.shape
    assert count.shape==totals.shape==w.shape and (count>=0).all() and (totals>=0).all()
    def table(weights):
        raw=weights[mask]
        unsafe=np.bincount(cell[group],weights=raw,minlength=15)
        errors=np.bincount(3*task[slot]+(length>1).astype(np.int64)+(length>5),weights=weights,minlength=15)
        force=endpoints(group,k,raw,cell,15)
        return np.column_stack([errors,unsafe,force]).reshape(5,3,4)
    scale=np.stack([count,totals])
    v=np.stack([np.stack([table(a*h) for a in (np.ones_like(w),w,1-w,(anchor>0).astype(float))]) for h in scale])
    exact=np.stack([np.bincount(cell,weights=i,minlength=15).reshape(5,3) for i in (n,k)])
    np.testing.assert_allclose(v[:,0,...,:2]-v[:,1,...,:2],v[:,2,...,:2],atol=1.e-9)
    assert (v[:,2,...,2]>=v[:,0,...,2]-v[:,1,...,3]-1.e-8).all()
    assert (v[:,2,...,3]<=v[:,0,...,3]-v[:,1,...,2]+1.e-8).all()
    return v,exact

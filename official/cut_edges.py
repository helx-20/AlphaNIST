"""Audit per-pair release times and account for every difference at its own onset."""
import numpy as np
from proposal_interaction import costs
from stream_order import FIRST,CLOCK
from slot_score import record as measured


def record(v):
    if not len(v):
        return dict(total=0.,absolute=0.,maximum=None,max_share=None,negative=0,effective=None)
    return measured(v)


REMAIN=(8,16,24,32)


def pair(extra,summary):
    panels=[u for u in extra['panels'] if u['t']>=FIRST]
    assert tuple(u['t'] for u in panels)==CLOCK
    flags=np.concatenate([u['use'].numpy()[:,2:] for u in panels])
    tick=np.concatenate([np.full(len(u['use']),u['t']) for u in panels])
    offset=32-tick%32
    steps=extra['steps'].numpy()
    spent=extra['spent'].numpy()
    gain=extra['gain'].numpy()
    rest=extra['residual'].numpy()
    n=len(tick)
    assert flags.shape==steps.shape==gain.shape==(n,2) and flags.dtype==np.bool_
    assert rest.shape==spent.shape==(n,3,2) and spent.dtype==np.int16 and rest.dtype==np.float64
    assert np.isfinite(gain).all() and np.isfinite(rest).all()
    assert (steps>0).all() and (steps<=350).all()
    # Absolute times, independent of the launch-side calculation.
    ends=tick[:,None]+steps
    close=(tick//32)[:,None]*32+np.array([32,64,96])
    got=np.minimum(ends[:,None,:],close[:,:,None])-tick[:,None,None]
    np.testing.assert_array_equal(got,spent)
    assert (rest[(ends.max(1)[:,None]<=close)]==0.).all()
    all_rows=np.column_stack([steps.mean(1),gain])
    short_rows=np.concatenate([spent.mean(2,keepdims=True),gain[:,None,:]-rest],axis=2)
    np.testing.assert_allclose((flags.T@all_rows).ravel(),summary[11:],rtol=1.e-10,atol=1.e-9)
    return flags,offset,all_rows,short_rows


def summarize(data,original,block):
    """A group's coefficients are taken from the whole list. Rounding occurs only in the note."""
    keep,offset,full,short=[np.concatenate(r) for r in zip(*data,strict=True)]
    partial=keep.T@short.reshape(len(keep),9)
    v=block.sum(0)
    main,all_costs,_,valid=costs(v[None])
    a,_,_,ok=costs(original.sum(0,keepdims=True))
    assert valid[0] and ok[0]
    assert np.isin(offset,REMAIN).all()
    np.testing.assert_allclose((keep.T@full).ravel(),v[11:],rtol=1.e-10)
    n=v[4]
    c=v[1]/v[0]
    out={}
    def stats(x):
        return dict(n=len(x),cost=float(x[:,0].sum()),raw=record(x[:,1]),adam=record(x[:,2]))
    for j,cap in enumerate((16,32)):
        mask=keep[:,j]
        assert mask.any()
        rate=full[mask].sum(0)/n
        post=v[2:4]/v[0]-rate[1:]
        item=out[str(cap)]=dict(full=stats(full[mask]),edge={})
        for e in range(3):
            trial=short[:,e]
            z=partial[j].reshape(3,3)[e]/n
            y=trial[mask]
            step=c+z[0]
            total=step*(v[2:4]/v[0]-z[1:])
            rel=(total-all_costs[0,j+2])/a[0]
            buckets={}
            add=[]
            for k in REMAIN:
                b=mask&(offset==k)
                diff=full[b]-trial[b]
                d,r=diff[:,0],diff[:,1:]
                assert (d>=0).all()
                value=(step*r-d[:,None]*post)/(n*a[0])
                add.append(value.sum(0))
                buckets[str(k)]=dict(full=stats(full[b]),cut=stats(trial[b]),saved=float(d.sum()),
                                     returned=r.sum(0).tolist(),contribution=value.sum(0).tolist(),
                                     zero=int((d==0).sum()),impact=[record(q) for q in value.T])
            assert sum(x['full']['n'] for x in buckets.values())==len(y)
            np.testing.assert_allclose(np.stack(add).sum(0),rel,rtol=1.e-9,atol=1.e-11)
            item['edge'][str(e+1)]=dict(cut=stats(y),D=float(z[0]),G=z[1:].tolist(),
                                        J=total.tolist(),relative=rel.tolist(),offsets=buckets)
    rows=np.stack([(m.T@x.reshape(len(m),9)).ravel() for m,_,_,x in data]).reshape(len(block),2,18).sum(1)
    np.testing.assert_allclose(rows.sum(0),partial.ravel(),rtol=1.e-9,atol=1.e-8)
    return rows,out

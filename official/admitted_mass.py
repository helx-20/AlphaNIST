"""Measure concentration of actual per-epoch coefficients on failing transitions."""
import numpy as np
from failure_mass import summary,from_counts
from state_risk import load
from tree_slots import SLOT_FIELDS


def ordinary(folder,seeds,ticks):
    """The ordinary arm uses each terminal exactly once per epoch."""
    parts=[]
    for seed in seeds:
        a=load(folder/f'control-{seed}.pt')
        assert a['ticks']==ticks and a['seed']==seed and a['mode']=='control'
        assert a['slots']['fields']==list(SLOT_FIELDS)
        v=a['slots']['counts'].numpy()
        assert v.shape==(3,8192,8) and not v[[0,2]].any() and v[1,:,0].sum()==ticks*4096
        parts.append(v[1])
    total=np.concatenate(parts)
    any_bad,safe,early=total[:,2],total[:,3],total[:,7]
    assert ((0<=early)&(early<=safe)&(safe<=any_bad)).all()
    return dict(any=any_bad,safety=safe,timeout=any_bad-safe,early=early,later_safety=safe-early)


def coefficient_stats(roots,slots,coeff,baseline):
    """Sum before squaring within an original episode and within an initial slot."""
    assert roots.shape==slots.shape==coeff.shape and roots.ndim==1
    assert np.isfinite(coeff).all() and (coeff>=0).all() and (slots>=0).all()
    keep=coeff>0
    w=coeff[keep]
    s=slots[keep]
    # IDs include rank offsets and may be as large as the number of steps.
    _,j=np.unique(roots[keep],return_inverse=True)
    r=np.bincount(j,weights=w)
    b=np.bincount(s,weights=w,minlength=len(baseline) if baseline is not None else 0)
    out=summary(len(w),len(r),np.count_nonzero(b),w.sum(),w@w,r@r,b@b)
    if baseline is not None:
        assert b.shape==baseline.shape
        common=(baseline>0)&(b>0)
        added=(baseline==0)&(b>0)
        lost=(baseline>0)&(b==0)
        out['support']=dict(shared=int(common.sum()),added=int(added.sum()),lost=int(lost.sum()),
                            added_terminals=int(added[s].sum()),added_mass=float(b[added].sum()),
                            lost_terminals=int(baseline[lost].sum()))
        assert common.sum()+added.sum()==out['slots']
        assert common.sum()+lost.sum()==np.count_nonzero(baseline)
    return out


def profile(rows,ages,loss,baseline=None):
    """Failure coverage on the same rollouts under both reductions, by cause and age."""
    assert len(rows)==len(ages) and ((ages>=1)&(ages<=350)).all()
    safe=rows[:,3]==1
    assert (safe|(ages==350)).all()
    masks=dict(any=np.ones(len(rows),bool),safety=safe,timeout=~safe,
               early=ages<=5,later_safety=safe&(ages>5))
    out={}
    for k,mask in masks.items():
        base=baseline[k] if baseline is not None else None
        roots,slots=rows[mask,1:3].T.astype(np.int64)
        # The collection ledger keeps the float64 normalization. RiskDraw
        # casts it to float32 when assigning batch.loss_weight.
        w=rows[mask,5].astype(np.float32).astype(np.float64)
        v=dict(loss=coefficient_stats(roots,slots,w,base),
               draw=coefficient_stats(roots,slots,rows[mask,6],base))
        if base is not None:
            v['ordinary']=from_counts(base,np.ones_like(base))
        out[k]=v
    for name in out['any']:
        for left,parts in [('any',('safety','timeout')),('safety',('early','later_safety'))]:
            for key in ('events','mass','leaf_sq'):
                np.testing.assert_allclose(out[left][name][key],sum(out[c][name][key] for c in parts),rtol=1e-10)
    return dict(actual='loss' if loss else 'draw',per_epoch=out)

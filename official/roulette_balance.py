"""Check low-pair balance on fresh streams with fixed external slot labels."""
import numpy as np
from state_risk import load
from matched import sha


def reference(parent):
    """Fix empirical timeout rates before using the new roulette outcomes."""
    paths=[parent/tag/'control.pt' for tag in ('calibration53','calibrationRepeat53')]
    counts=np.zeros(8192)
    timeouts=counts.copy()
    tags=None
    for path in paths:
        a=load(path)
        assert a['mode']=='control'
        task=a['cells'].numpy()%5
        if tags is not None:
            assert np.array_equal(task,tags)
        tags=task
        x=a['observations'].numpy()
        use=x[x[:,0]<len(a['wanted'])]
        use=use[a['wanted'].numpy()[use[:,0].astype(int)]]
        assert len(use)==40960 and len(np.unique(use[:,0]))==40960
        slots=use[:,1].astype(int)
        counts+=np.bincount(slots,minlength=len(task))
        timeouts+=np.bincount(slots,weights=use[:,4]-use[:,5],minlength=len(task))
    mu=np.bincount(tags,weights=timeouts)/np.bincount(tags,weights=counts)
    score=np.divide(timeouts,counts,out=mu[tags],where=counts>0)
    return dict(inputs=[sha(p) for p in paths],unseen=int((counts==0).sum())),tags,score


def compare_pairs(a,tags,score):
    """Pair selection may depend on past outcomes. Score both members before the coin."""
    assert a['mode']=='combo'
    pairs=a['pairs'].numpy()
    issued=a['issued'].numpy()
    wanted=a['wanted'].numpy()
    use=pairs[(pairs<len(wanted)).all(1)]
    use=use[wanted[use].all(1)]
    slots=issued[use]
    task=tags[slots]
    assert len(np.unique(use))==2*len(use) and (task[:,0]==task[:,1]).all()
    r=(a['p']/a['q']).float().numpy()[slots]
    assert (r[:,0]==r[:,1]).all()
    return task[:,0],score[slots],r[:,0]


def summary(batches):
    task,x,r=[np.concatenate(col) for col in zip(*batches,strict=True)]
    def row(sel):
        a=x[sel]
        diff=a[:,0]-a[:,1]
        den=np.sqrt(diff@diff)
        weighted=diff*r[sel]
        d=np.linalg.norm(weighted)
        return dict(pairs=len(a),drop=float(a[:,0].mean()),keep=float(a[:,1].mean()),
                    unequal=int((diff!=0).sum()),difference_pp=100*float(diff.mean()),
                    signed_sum_over_rms=float(diff.sum()/den) if den else None,
                    weighted_signed_sum_over_rms=float(weighted.sum()/d) if d else None)
    return dict(all=row(task>=0),by_task=[row(task==i) for i in range(5)])

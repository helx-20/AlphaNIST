"""One global rank table. The sampler does not receive task identifiers."""
import numpy as np

BANDS=32
STRENGTH=8.


def bands(score):
    """Partition by global order. All equal scores receive the same band."""
    assert score.ndim==1 and len(score)>=BANDS and np.isfinite(score).all()
    assert 0<=score.min()<=score.max()<=1.
    edges=np.sort(score)[np.arange(1,BANDS)*len(score)//BANDS]
    return np.searchsorted(edges,score,side='right')


def risk(score,visits,failed,corrected,corrected_bad):
    """Use effective completed counts locally and correct within-band probabilities globally.

    For each initial draw i at time t, corrected weights use 1/(N q_t(i)).
    Unweighted visits are the evidence for that individual slot. Both counts
    may include the same exponential decay, applied at the same time.
    """
    group=bands(score)
    for arr in (visits,failed,corrected,corrected_bad):
        assert arr.shape==score.shape and np.isfinite(arr).all() and arr.min()>=0
    assert np.all(failed<=visits) and np.all(corrected_bad<=corrected)
    assert np.array_equal(visits>0,corrected>0) and np.array_equal(failed>0,corrected_bad>0)
    def sums(v):
        return np.bincount(group,weights=v,minlength=BANDS)
    mass=sums(corrected)
    failures=sums(corrected_bad)
    count=sums(np.ones(len(score)))
    initial=sums(score)/np.maximum(count,1.)
    # A band without observations retains its original mean. Empty bands never get drawn.
    mean=np.divide(failures,mass,where=mass>0,out=initial.copy())
    posterior=(failed+STRENGTH*mean[group])/(visits+STRENGTH)
    assert np.isfinite(posterior).all() and posterior.min()>=0 and posterior.max()<=1
    return posterior,dict(slots=count.astype(int).tolist(),prior=initial.tolist(),
                          corrected=mass.tolist(),failed=failures.tolist(),mean=mean.tolist())


def smooth(scores):
    assert scores.ndim==1 and np.isfinite(scores).all() and (scores>=0).all()
    return np.sqrt(scores) if np.any(scores) else np.ones_like(scores)

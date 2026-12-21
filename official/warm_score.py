"""Stopping and release criteria for fixed-policy undiscounted returns."""
import math
import numpy as np

from value_check import AGES, score
from five import TASKS


BINS = (0.,.005,.01,.02,.05,.10,.20,.40,.60,.80,1.)


def plateau(trace):
    """A complete pass, then four more half-pass checks with <0.5% relative gain."""
    v=np.asarray(trace,dtype=float)
    assert v.ndim==1 and np.isfinite(v).all() and (v>=0).all()
    if len(v)<6:
        return False
    previous=v[:-4].min()
    return bool(v.min()>.995*previous or previous==0.)


def calibration(q,y):
    q=np.asarray(q,dtype=float)
    y=np.asarray(y,dtype=bool)
    assert len(q) and len(y)==len(q)
    ix=np.searchsorted(BINS[1:-1],q,side='right')
    n=np.bincount(ix,minlength=len(BINS)-1)
    count=np.bincount(ix,weights=y,minlength=len(n))
    pred=np.bincount(ix,weights=q.clip(0.,1.),minlength=len(n))
    assert n.sum()==len(y) and count.sum()==y.sum()
    return dict(edges=list(BINS),n=n.tolist(),fail=count.astype(int).tolist(),sum_clipped=pred.tolist(),
                ece=float(abs(pred-count).sum()/len(y)))


def metrics(q,y,prior,slots):
    """Signed bias and a slot-clustered descriptive SE, conditional on this bank."""
    q,y=np.asarray(q,dtype=float),np.asarray(y)
    assert 0<prior<1 and q.shape==y.shape and y.dtype==np.bool_
    slots=np.asarray(slots)
    assert slots.shape==q.shape and slots.min()>=0 and slots.max()<8192
    m=score(q,y)
    delta=q-y
    group=np.bincount(slots,weights=delta-delta.mean())
    g=len(np.unique(slots))
    se=(np.linalg.norm(group)*math.sqrt(g/(g-1))/len(q) if g>1 else None)
    m.update(mse=float(np.square(delta).mean()),zero_mse=m['rate'],
             prior_mse=float(np.square(prior-y).mean()),slots=g,
             bias_se_slots=None if se is None else float(se),reliability=calibration(q,y))
    return m


def breakdown(q, lengths, failed, slots, tasks, prior):
    """Episode-major input. At age t the next action is t+1."""
    lengths,failed,slots,tasks=map(np.asarray,(lengths,failed,slots,tasks))
    assert 1<=lengths.min()<=lengths.max()<=350 and lengths.ndim==1
    assert failed.shape==tasks.shape==slots.shape==lengths.shape
    assert tasks.min()>=0 and tasks.max()<5 and failed.dtype==np.bool_
    assert np.all(np.isfinite(q)) and q.shape==(int(lengths.sum()),)
    m=metrics(q,np.repeat(failed,lengths),prior,np.repeat(slots,lengths))
    ages={}
    at=lengths.cumsum()-lengths
    for t in AGES:
        alive=lengths>t
        if not alive.any():
            ages[str(t)]=None
            continue
        v=q[at[alive]+t]
        y=failed[alive]
        row=metrics(v,y,prior,slots[alive])
        task=tasks[alive]
        row['by_task']={}
        for j,name in enumerate(TASKS):
            a=task==j
            if a.any():
                row['by_task'][name]=score(v[a].astype(float),y[a])
        ages[str(t)]=row
    return dict(all_steps=m,ages=ages,prior=prior)


def gate(result):
    """Apply the same accuracy gate to development and the unopened check set."""
    totals=result['all_steps']
    reset=result['ages']['0']
    checks=dict(all_mse=totals['mse']<min(totals['prior_mse'],totals['zero_mse']),
                all_bias=abs(totals['bias'])<=.01,reset_bias=abs(reset['bias'])<=.01)
    for t in ('256','320'):
        row=result['ages'][t]
        checks['count_'+t]=row is not None and row['n']>=100
        checks['bias_'+t]=row is not None and abs(row['bias'])<=.1
        checks['mse_'+t]=row is not None and row['mse']<row['prior_mse']
    return dict(passed=all(checks.values()),checks=checks)


def choose(candidates):
    assert set(candidates)=={'plain','clock'}
    for key in ('plain','clock'):
        c=candidates[key]
        if plateau(c['trace']) and gate(c['report'])['passed']:
            return key
    return None

"""Compare fixed risk rankings on subsequent starts of the non-branching refresh run.

The sampling law is fixed within each window. Never use the new table for a
reset born on the refresh tick. No future outcomes cross either refit boundary.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from global_transfer import predictions, labels, detail
from pool_evidence import inputs
from pool_catalog import WIDTH, SEEDS, score_table
from pool_publish import OFFICIAL, BANK, REFERENCE, CLASSIFIER
from state_risk import load, digest

END = (64000, 128000, 160000)
NAME = 'SearchFlowplainS66U5000'


def select(t, stage, ends=END, horizon=350):
    """With t=0 at initialization, a maximal length episode finishes at t+horizon."""
    assert len(ends)==3 and 0<=stage<len(ends) and horizon>0
    assert 0<ends[0]<ends[1]<ends[2] and t.dtype.kind in 'iu'
    lo=ends[stage-1]+1 if stage else 0
    hi=ends[stage]-horizon
    assert lo<=hi
    return (t>=lo)&(t<=hi)


def tally(slot, y, p, q):
    assert slot.shape==y.shape and slot.ndim==1 and len(y)>0
    assert slot.dtype.kind in 'iu' and y.dtype.kind in 'iu' and np.isin(y,[0,1,2]).all()
    assert slot.min()>=0 and slot.max()<len(p) and p.shape==q.shape and q.ndim==1
    for d in (p,q):
        assert d.min()>0 and abs(d.sum()-1)<1.e-10
    count=np.bincount(3*slot.astype(np.int64)+y,minlength=3*len(p)).reshape(-1,3)
    w=p/q
    weighted=count*w[:,None]
    assert abs(np.sum(weighted)-np.sum(w[slot]))<1.e-8*len(y)
    return weighted, count, float(count.sum(1)@(w*w))


def check_draws(draws, tables, seed, width=WIDTH, ends=END):
    assert draws['seed']==760000+seed and draws['tick']==ends[-1]
    assert draws['after']==list(ends[:-1])
    recorded=draws['versions'].numpy()
    assert recorded.shape==(3,len(tables[0]))
    np.testing.assert_allclose(recorded,tables,rtol=2.e-14,atol=0)
    raw=draws['resets'].numpy()
    assert raw.dtype.kind in 'iu' and raw.shape==(draws['total'],2)
    at,s=raw.astype(np.int64).T
    u=draws['uniforms'].numpy()
    assert len(u)==len(s) and u.dtype==np.float64 and u.min()>=0 and u.max()<1
    assert (np.diff(at//width)>=0).all() and 0<=at.min() and at.max()<(ends[-1]+1)*width
    assert np.array_equal(np.sort(at[:width]),np.arange(width))
    cut=np.searchsorted(at//width,ends[:-1],side='right')
    assert cut.tolist()==draws['reset_offset']
    left=0
    for i,right in enumerate([*cut,len(s)]):
        assert right>left
        cdf=recorded[i].cumsum()
        assert abs(cdf[-1]-1)<1.e-10
        cdf[-1]=1.
        assert np.array_equal(s[left:right],np.searchsorted(cdf,u[left:right],side='right'))
        left=right
    return recorded


def read(folder, rank, audit, p, tables):
    seed=SEEDS[rank]
    raw=folder/f'control-{seed}.pt'
    cov=folder/f'coverage-control-{seed}.pt'
    assert audit['seed']==seed and digest(raw)==audit['record'] and digest(cov)==audit['coverage']
    rec,bill=load(raw),load(cov)
    assert rec['seed']==seed and rec['bank']==BANK and rec['ticks']==END[-1]
    assert rec['proposal']['reference']==REFERENCE
    recorded=check_draws(rec['draw_summary'],tables,seed)
    x=bill['rows'].numpy()
    assert x.dtype==np.float64 and x.ndim==2 and x.shape[1]==7 and np.isfinite(x).all()
    assert np.array_equal(x[:,:4],x[:,:4].astype(np.int64))
    end,origin,index,safe=x[:,:4].astype(np.int64).T
    assert len(np.unique(origin))==len(origin)==audit['raw_failures']
    assert end.min()>=0 and end.max()<WIDTH*END[-1] and (np.diff(end)>0).all()
    assert np.isin(safe,[0,1]).all() and (end>=origin).all()
    assert np.all((end-origin)[safe==0]==349*WIDTH)
    stage=np.searchsorted(END[:-1],origin//WIDTH,side='left')
    assert np.array_equal(x[:,4],(p[index]/recorded[stage,index]).astype(np.float32))
    clock,slot,y=labels(rec,bill,rank)
    assert np.all(clock//WIDTH%2==rank)
    t=clock//(2*WIDTH)
    result=[]
    for k,q in enumerate(recorded):
        use=select(t,k)
        assert (y[use]>0).sum()==select(origin//WIDTH,k).sum()
        assert np.all(stage[select(origin//WIDTH,k)]==k)
        result.append(tally(slot[use],y[use],p,q))
    return result


@torch.no_grad()
def run(root):
    path=Path(NAME+'.json')
    audit=json.loads(path.read_bytes())
    assert audit['stem']==NAME and audit['updates']==5000 and audit['arm']=='control'
    assert audit['start']==OFFICIAL and audit['solver_faults']==0
    assert audit['log']==digest(Path(NAME+'.log')) and audit['reference']['sha']==REFERENCE
    tasks,risk,p,q=inputs(root)
    original,prior=predictions(root,'original',0)
    assert original['classifier']==CLASSIFIER and np.array_equal(risk,prior)
    models=[(dict(**original,at=0),prior)]
    tables=[q]
    for j in (1,2):
        for key in ('flowplain','flowtree'):
            stamp,scores=predictions(root,key,j)
            assert stamp.pop('retrospective') and stamp['at']==END[j-1]
            stamp['same_run']=key=='flowplain'
            models.append((stamp,scores))
            if key=='flowplain':
                proof=audit['refresh'][j-1]
                assert stamp['model']==proof['sha'] and stamp['classifier']==proof['fit']['current']
                base,proposal=score_table(torch.tensor(tasks,dtype=torch.long),torch.from_numpy(scores))
                assert np.array_equal(base.numpy(),p)
                tables.append(proposal.numpy())
    folder=root/'target20'/'search'/NAME
    data=[read(folder,k,source,p,tables) for k,source in enumerate(audit['ranks'])]
    assert len(data)==2
    periods=[]
    for k,end in enumerate(END):
        hist,count,squares=(np.sum(v,axis=0) for v in zip(*(worker[k] for worker in data),strict=True))
        assert count.sum()>0 and count[:,1:].sum()>0
        lo=END[k-1]+1 if k else 0
        out=[]
        for stamp,score in models:
            if stamp['at']>lo:
                continue
            selected=stamp['at']==max(0,lo-1) and stamp['fit']!='flowtree'
            out.append(dict(**stamp,used_for_draws=selected,weighted=detail(hist,score,p,tasks)))
        assert len(out)==1+2*k and sum(row['used_for_draws'] for row in out)==1
        periods.append(dict(first=lo,last=end-350,end=end,complete=int(count.sum()),
                            distinct=int((count.sum(1)>0).sum()),counts=count.sum(0).tolist(),
                            weighted=hist.sum(0).tolist(),ess=float(hist.sum()**2/squares),models=out))
    return dict(arm=NAME,audit=digest(path),parent=OFFICIAL,bank=BANK,reference=REFERENCE,
                ranks=[{k:r[k] for k in ('seed','record','coverage')} for r in audit['ranks']],
                periods=periods)


if __name__=='__main__':
    assert len(sys.argv)==2
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

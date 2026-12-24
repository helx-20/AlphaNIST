"""Which later training failures would earlier reset scores have missed?

A score may only be applied to new physical resets after its training window.
This script never reads evaluation outcomes or generates a new proposal.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import TASKS
from grow_future import audit,donor,tape,METHODS,STEPS,AGES
from grow_novel import rows_for
from pool_evidence import inputs
from pool_publish import BANK,REFERENCE,TABLE
from uniform_transfer import tails,CUTS


def periods(n):
    assert n==7000 and STEPS[n]==(64000,128000,192000)
    for i in range(7):
        start=i*32000
        # Reset on the refresh tick was drawn before the new table could be used.
        first=start+int(start>0 and start in STEPS[n])
        last=start+32000-350
        j=np.searchsorted(STEPS[n],[first,last],side='left')
        assert j[0]==j[1]==i//2
        yield first,last,i//2


def marks(tasks,p,q):
    """Global top fractions and separate within-task rankings. Split boundary ties by p mass."""
    global_keep=tails(q,p)
    local_keep=np.empty_like(global_keep)
    for k in range(5):
        where=tasks==k
        a,b=q[where],p[where]
        local_keep[:,where]=tails(a/a.sum(),b/b.sum())
    assert (local_keep[0]<=local_keep[1]).all()
    return np.stack((global_keep,local_keep))


def tally(rows,first,last,p,q):
    count=np.zeros(len(p),np.int64)
    raw=np.zeros((2,len(p)),np.int64)
    mass=np.zeros_like(raw,dtype=np.float64)
    by_rank=[]
    for r in rows:
        a,b=np.searchsorted(r['when'],[first,last+1])
        assert a<b
        ok=(r['where']>=a)&(r['where']<b)
        assert np.array_equal(ok,(r['birth']>=first)&(r['birth']<=last))
        assert np.all(r['terminal'][ok]<=last+349)
        count+=np.bincount(r['slots'][a:b],minlength=len(p))
        for k in (0,1):
            mask=ok&(r['safety']==1-k)
            v=r['slot'][mask]
            raw[k]+=np.bincount(v,minlength=len(p))
            mass[k]+=np.bincount(v,weights=r['weight'][mask],minlength=len(p))
        by_rank.append(dict(first=int(a),after=int(b),draws=int(b-a),failed=int(ok.sum())))
    draws=count*(p/q)
    assert np.all(mass.sum(0)<=draws*(4/3+1.e-6))
    assert np.all(raw.sum(0)<=4*count) and np.array_equal(raw>0,mass>0)
    assert count.sum()==sum(v['draws'] for v in by_rank)
    assert raw.sum()==sum(v['failed'] for v in by_rank)
    stamp=sha256(count.astype('<i8').tobytes()+raw.astype('<i8').tobytes()+mass.astype('<f8').tobytes())
    return count,raw,draws,mass,by_rank,stamp.hexdigest()


def overlap(previous,current,w):
    # Couple fractional boundary ties with the same uniform index per slot.
    assert (w>=0).all() and w.sum()>0 and previous.shape==current.shape==(2,len(w))
    both=np.minimum(previous,current)
    old=previous-both
    new=current-both
    hold=np.stack((both,old,new,1-np.maximum(previous,current)))
    assert np.all(hold>=0)
    z=hold@w
    np.testing.assert_allclose(z.sum(0),w.sum(),rtol=1.e-11)
    assert np.allclose((current-previous)@w,z[2]-z[1])
    return z.T.tolist()


def describe(tasks,p,masks,count,raw,draws,mass):
    out=[]
    for i in range(-1,5):
        use=np.ones(len(tasks),dtype=bool) if i<0 else tasks==i
        m=mass[:,use]
        failure=m.sum(0)
        assert failure.sum()>0 and (draws[use].sum()>0)
        keep=masks[:,:,:,use]
        assert keep.shape==(3,2,2,int(use.sum()))
        ranks={}
        for j,name in enumerate(('global','local')):
            k=keep[:,j]
            # [model, cutoff, safety or pure timeout]
            found=k@m.T
            share=k@p[use]
            if i<0 or j==1:
                np.testing.assert_allclose(share/p[use].sum(),np.tile(CUTS,(3,1)),atol=1.e-10)
            diffs=[overlap(old,k[2],failure) for old in k[:2]]
            for v,old in zip(diffs,found[:2],strict=True):
                same,lost,gain,none=np.array(v).T
                np.testing.assert_allclose(same+lost,old.sum(1),atol=1.e-9)
                np.testing.assert_allclose(same+gain,found[2].sum(1),atol=1.e-9)
            ranks[name]=dict(target=share.tolist(),hit=found.tolist(),overlap=diffs)
        out.append(dict(draws=int(count[use].sum()),raw=raw[:,use].sum(1).tolist(),
                        weighted_draws=float(draws[use].sum()),failure=m.sum(1).tolist(),
                        prevalence=float(failure.sum()/draws[use].sum()),**ranks))
    for name in ('global','local'):
        for key in ('target','hit','overlap'):
            np.testing.assert_allclose(out[0][name][key],np.sum([v[name][key] for v in out[1:]],0),atol=1.e-8)
    return out

def run(root,method):
    assert method in METHODS
    n=7000
    tasks,_,p,q=inputs(root)
    d,proof=audit(method,n)
    proposals,ids=donor(root,d,tasks,p)
    for rank in range(2):
        tape(root,d,rank,proposals,None)
    rows=rows_for(root,d,p,[68,69])
    all_masks=np.stack([marks(tasks,p,z) for z in (q,*proposals.numpy())])
    windows=[]
    for i,(lo,hi,j) in enumerate(periods(n)):
        count,raw,draws,mass,parts,stamp=tally(rows,lo,hi,p,proposals[j].numpy())
        masks=all_masks[[0,1,j+1]]
        if i<2:
            assert np.array_equal(masks[1],masks[2])
        z=describe(tasks,p,masks,count,raw,draws,mass)
        windows.append(dict(start=58000+1000*i,first=lo,last=hi,using=AGES[j]*1000,
                            by_rank=parts,proof=stamp,groups=z))
    return dict(stem=d['stem'],method=method,proof=proof,bank=BANK,reference=REFERENCE,
                tables=[TABLE,*ids],cuts=list(CUTS),groups=['all',*TASKS],models=['initial','frozen58','current'],
                counts=['safety','timeout'],comparison=['initial','frozen58'],
                categories=['both','older_only','current_only','neither'],windows=windows)


if __name__=='__main__':
    torch.set_num_threads(4)
    name=METHODS[int(sys.argv[2])]
    print(json.dumps(run(Path(sys.argv[1]),name),allow_nan=False,separators=(',',':')))

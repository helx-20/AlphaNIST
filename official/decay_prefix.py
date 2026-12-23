"""First observed divergence before a half-life can affect the reset probabilities."""
import json
import sys
from pathlib import Path

import numpy as np

from decay_data import STAMP,manifest
from decay_design import PAIRS,grid,check
from memory_replay import STARTS
from online_starts import FIELDS
from prior_factorial import issue_draws
from state_risk import digest,load


def common(left,right):
    """Compare a sequence up to the shorter length. Return the first changed index."""
    assert left.ndim==right.ndim==1
    n=min(len(left),len(right))
    ids=np.flatnonzero(left[:n]!=right[:n])
    return dict(sizes=[len(left),len(right)],compared=n,changed=len(ids),
                first=int(ids[0]) if len(ids) else None)


def rollout(rows,cut):
    """Compare actions at or before cut. A start at cut has not taken its first action."""
    end,lane,slot,length,status,_,ticket=rows.T
    take=end-length<cut
    tick=(end-length)[take]
    assert ((tick>=0)&(length[take]>0)&(status[take]>0)).all()
    # Exactly one start per lane at tick 0. All lanes are followed up to cut.
    assert np.array_equal(np.sort(lane[take][tick==0]),np.arange(4096))
    end=end[take]
    time=np.minimum(end,cut)-tick
    np.testing.assert_array_equal(np.bincount(lane[take],time,minlength=4096),np.full(4096,cut))
    index=tick.astype(np.int64)*4096+lane[take]
    assert len(np.unique(index))==len(index)
    return index,slot[take],time,np.where(end<=cut,status[take],0)


def divergence(l,r,cut):
    """A later terminal must not leak backward into earlier comparisons."""
    a,x,t,y=rollout(l,cut)
    b,u,v,w=rollout(r,cut)
    which,i,j=np.intersect1d(a,b,assume_unique=True,return_indices=True)
    good=x[i]==u[j]
    disagreement=(t[i]!=v[j])|(y[i]!=w[j])
    ended=which[good&disagreement]//4096+np.minimum(t[i],v[j])[good&disagreement]
    unmatched=np.setxor1d(a,b,assume_unique=True)
    altered=np.r_[unmatched,which[~good]]
    return dict(cut=int(cut),starts=[len(a),len(b)],same_time_lane=len(i),
                same_slot=int(good.sum()),open_mismatch=int((~good).sum()),
                first_different_start=int(altered.min()//4096) if len(altered) else None,
                same_slot_changed_end=int(len(ended)),
                first_different_end=int(ended.min()) if len(ended) else None)


def traces(root,method,first,rank,r):
    t=grid()[method+str(first)]
    s=first+rank
    f=t.folder(root/'target20')/f'control-{s}.pt'
    assert digest(f)==r['ranks'][rank]['record']
    a=load(f)
    log=a['draw_summary']
    assert a['seed']==s and log['seed']==s+760000 and list(log['fields'])==list(FIELDS)
    assert log.get('proposal','history')==method
    assert log.get('half',9600)==(9600 if method=='history' else 28800)
    assert log.get('mix',.5)==.5
    np.testing.assert_array_equal(log['boundaries'],STARTS)
    cells=a['slots']['cells'].numpy()
    counts=np.diff(log['limits'])
    u,ids,n=issue_draws(log,np.argsort(cells%5,kind='stable'),counts)
    rows=log['rows'].numpy()
    start=rows[:,0]-rows[:,3]
    assert ((start>=0)&(start<=32000)).all()
    idx=rows[:,6]
    ordered=np.empty_like(start)
    ordered[idx]=start
    assert (ordered[1:]>=ordered[:-1]).all()
    np.testing.assert_array_equal(np.bincount(np.searchsorted(STARTS,start,side='right')-1),counts)
    stop=int(STARTS[2])
    keep=start<stop
    m=int(keep.sum())
    assert n==int(counts[0]) and m==sum(counts[:2])
    assert int(idx[keep].max())==m-1
    return dict(cells=cells.copy(),u=u[:m].copy(),ids=ids[:m].copy(),rows=rows[keep].copy(),
                laws=log['laws'].numpy().copy(),record=digest(f))


def compare(a,b):
    np.testing.assert_array_equal(a['cells'],b['cells'])
    np.testing.assert_array_equal(a['laws'][0],b['laws'][0])
    slots=common(a['ids'],b['ids'])
    uniforms=common(a['u'],b['u'])
    tv=.5*np.abs(a['laws']-b['laws']).sum(1)
    early,full=[divergence(a['rows'],b['rows'],t) for t in STARTS[1:3]]
    if early['first_different_start'] is None and early['first_different_end'] is None:
        assert tv[1]<1e-12
    different=any(x is not None for x in (full['first_different_start'],full['first_different_end'],
                                           slots['first'],uniforms['first'])) or tv[1]>1e-12
    return dict(records=[a['record'],b['record']],by_issuance=slots,uniforms=uniforms,
                tv=tv.tolist(),before_first=early,before_second=full,different=bool(different))


def run(root,first):
    assert first in PAIRS
    names=['history','long']
    reports=[check(root,k+str(first))[0] for k in names]
    rows=[]
    for rank in range(2):
        for k in ('bank','initial','material','seed'):
            assert reports[0]['ranks'][rank][k]==reports[1]['ranks'][rank][k]
        a,b=[traces(root,k,first,rank,r) for k,r in zip(names,reports,strict=True)]
        rows.append(dict(seed=first+rank,**compare(a,b)))
    return dict(plan=STAMP,first=first,methods=names,workers=rows)


if __name__=='__main__':
    assert len(sys.argv)==3 and list(PAIRS)==manifest()['pairs']
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

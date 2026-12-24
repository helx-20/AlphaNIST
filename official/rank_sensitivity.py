"""Sensitivity of the frozen 48-way ranking to shared evaluation slots, with training fixed.

This diagnostic never changes the locked winner or the replication rule.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five_banks import BANKS
from five_development import existing
from five_replay import record,reconstruct
from fixed_five import SEEDS,STAMP,TASKS,verify
from search_scoring import batch,expected
from seed_selection import entry,locked
from state_risk import digest,load


def read(root,ledger):
    """Obtain one aligned table per model. The same physical slots enter all contrasts."""
    refs=ledger['controls']
    ordered=ledger['ordered']
    records={}
    rows=[]
    for spec in ledger['reports']:
        w=spec['wave']
        f=Path(__file__).parent/f'develop{w}.json'
        assert digest(f)==spec['digest']
        report=json.loads(f.read_bytes())
        v=verify(report)
        if records:
            assert v==common
        else:
            common=v
        ctrl,methods=entry(report,w)
        host=report['machine']
        assert ctrl==refs[host]
        rows.extend(methods)
        records[w]=report
    assert rows==ordered
    updates=[(9,'ordinary',refs['eight']),(11,'ordinary',refs['original'])]
    for r in ordered:
        updates.append((r['wave'],r['method'],r))
    ids=[]
    all_delta=[]
    good={}
    tags_seen=set()
    for j,seed in enumerate(SEEDS):
        path=root/'fiveBanks'/str(seed)/'bank.pt'
        assert digest(path)==BANKS[seed]
        bank=load(path)
        cells=bank['cells'].long()
        ix=[expected(cells,seed+i) for i in range(8)]
        ids.append(batch(ix))
        tags=(cells[torch.tensor(ix)]//5).tolist()
        sign=None
        ctrl={}
        delta=[]
        for w,name,m in updates:
            r=records[w]
            host=r['machine']
            if w==11:
                folder,key=existing(root,name,w) if seed==8741 else (path.parent,name)
            else:
                folder,key=record(root/'transport50'/'review',w,seed,name)
            stamp=m['records'][j]
            assert stamp not in tags_seen
            tags_seen.add(stamp)
            v,y,order=reconstruct(folder,key,bank,seed,stamp,m['sha'],ix,tags)
            assert v==r['records'][j]['models'][name]
            assert [a[0] for a in order]==common[j]['initial']
            if sign is None:
                sign=order
            assert order==sign
            if name=='ordinary':
                ctrl[host]=y
            else:
                delta.append(y-ctrl[host])
                good[name]=r['contrasts'][name]
        all_delta.append(np.stack(delta,axis=-1))
    matrix=np.stack(all_delta)
    slots=np.stack(ids)
    assert matrix.shape==(*slots.shape,48) and slots.size==102400 and len(tags_seen)==250
    assert sum(len(np.unique(t)) for b in slots for t in b)==37530
    for j,m in enumerate(ordered):
        d=matrix[...,j]
        q=good[m['method']]
        assert int(d.sum())==m['net']==q['net']
        assert d.sum((1,2)).tolist()==q['by_bank'] and d.sum((0,2)).tolist()==q['by_task']
        assert ((d>0).sum(),(d<0).sum())==(q['wins'],q['losses'])
    return matrix,slots,good


def draw_by_task(matrix,slots,reps):
    """Use the exact per-task, per-bank samples from search_scoring.contrasts."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1]
    assert matrix.shape[:2]==(5,5) and np.isin(matrix,[-1,0,1]).all()
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    rng=np.random.default_rng(7341)
    x=np.zeros((5,reps,matrix.shape[-1]))
    for bank,where in zip(matrix,slots,strict=True):
        for i,(y,key) in enumerate(zip(bank,where,strict=True)):
            unique,inv=np.unique(key,return_inverse=True)
            n=np.bincount(inv)
            sums=np.stack([np.bincount(inv,weights=a) for a in y.T],axis=1)
            for j in range(0,reps,100):
                pick=rng.integers(0,len(n),size=(100,len(n)))
                # Count multiplicities once per block, including slots that never change outcomes.
                copies=np.stack([np.bincount(v,minlength=len(n)) for v in pick]).astype(float)
                denom=copies@n
                assert np.array_equal(denom,n[pick].sum(1))
                x[i,j:j+100]+=(copies@sums)/denom[:,None]
    return x*20.


def draw(matrix,slots,reps):
    return draw_by_task(matrix,slots,reps).mean(0)


def ranked(metric):
    """Index order is the registered sequence of waves, then the within-wave position."""
    assert metric.ndim==2 and np.isfinite(metric).all()
    order=np.argsort(-metric,kind='stable',axis=1)
    return np.argsort(order,axis=1)+1


def assess(matrix,slots,names,reps=5000):
    assert len(names)==matrix.shape[-1]==len(set(names)) and len(names)>=2
    boot=draw(matrix,slots,reps)
    # Treat floating-point roundoff in theoretically tied scores as a tie.
    boot=np.round(boot,12)
    total=matrix.sum((0,1,2))
    main=100.*total/slots.size
    full_rank=ranked(total[None,:])[0]
    first=int(np.argmin(full_rank))
    per=matrix.sum((1,2))
    dropped=total[None,:]-per
    short=ranked(dropped)
    rank=ranked(boot)
    positive=np.max(boot,axis=1)>0
    zero=int((~positive).sum())
    radius=float(np.percentile(np.max(abs(boot-main),axis=1),95))
    rows=[]
    for j,name in enumerate(names):
        freq=int(((rank[:,j]==1)&positive).sum())
        rows.append(dict(method=name,net=int(total[j]),pp=float(main[j]),rank=int(full_rank[j]),
                         central=np.percentile(boot[:,j],[2.5,97.5]).tolist(),
                         first_in_draws=freq,median_rank=float(np.median(rank[:,j])),
                         rank_without_bank=short[:,j].tolist(),net_without_bank=dropped[:,j].tolist()))
    loo=[]
    for i,seed in enumerate(SEEDS):
        head=int(np.argmin(short[i]))
        winner=names[head] if dropped[i,head]>0 else None
        loo.append(dict(omitted=seed,winner=winner,net_on_four=int(dropped[i,head]),
                        net_on_omitted=int(per[i,head]) if winner else None))
    assert sum(r['first_in_draws'] for r in rows)+zero==reps
    return dict(draws=reps,no_positive=zero,method=names[first] if total[first]>0 else None,
                max_absolute_error_p95_pp=radius,methods=rows,omit_one_bank=loo)


def run(root,path,sha):
    d=locked(path,sha)
    z,where,known=read(root,d)
    rows=assess(z,where,[r['method'] for r in d['ordered']])
    assert rows['method']==d['winner']
    for a in rows['methods']:
        b=known[a['method']]['macro']
        np.testing.assert_allclose([a['pp'],*a['central']],[b['pp'],*b['interval']],rtol=0,atol=1.e-10)
    return dict(locked=sha,manifest=STAMP,tasks=list(TASKS),banks=list(SEEDS),
                fixed_training=True,diagnostic_only=True,trials=where.size,**rows)


if __name__=='__main__':
    assert len(sys.argv)==4
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),allow_nan=False,indent=2))

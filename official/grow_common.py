"""Cumulative first failures on the same previously unfailed initial slots, at equal compute."""
import json
from pathlib import Path
import sys
import numpy as np

ORDER=('flatplain','growplain','growtree')


def mask_info(x,tasks):
    from hashlib import sha256
    assert x.dtype==np.bool_ and x.shape==tasks.shape
    return dict(total=int(x.sum()),by_task=np.bincount(tasks[x],minlength=5).tolist(),
                sha=sha256(np.packbits(x,bitorder='little').tobytes()).hexdigest())


def cells(seen,allowed,tasks):
    assert len(seen)==3 and all(not (v&~allowed).any() for v in seen)
    ix=sum(v.astype(np.int8)*(1<<j) for j,v in enumerate(seen))
    out={''.join(c for j,c in enumerate('UPT') if i&(1<<j)) or 'none':mask_info((ix==i)&allowed,tasks)
         for i in range(8)}
    assert sum(d['total'] for d in out.values())==allowed.sum()
    return out


def table(rows,allowed,tasks,stop,complete):
    # Only include reset draws with at least one action. With full follow-up use 350 steps.
    width=len(tasks)
    cut=stop-(349 if complete else 0)
    assert cut>0
    starts=np.zeros(width,np.int64)
    bad=np.zeros(width,bool)
    for r in rows:
        more=np.searchsorted(r['when'],cut)
        starts+=np.bincount(r['slots'][:more],minlength=width)
        use=(r['terminal']<stop)&(r['birth']<cut)
        assert np.array_equal(use,r['where']<more) if complete else (r['where'][use]<more).all()
        bad[r['slot'][use]]=True
    assert not (bad&(starts==0)).any()
    total=int(starts[allowed].sum())
    seen=allowed&bad
    draws=[int(starts[allowed&(tasks==i)].sum()) for i in range(5)]
    assert sum(draws)==total
    return dict(birth_before=cut,draws=int(starts.sum()),eligible=total,draws_by_task=draws,
                touched=mask_info(allowed&(starts>0),tasks),failed=mask_info(seen,tasks),
                per_10k=10000*int(seen.sum())/total if total else None),seen,bad


def boundary(rows,added,tasks,split,stop):
    # Multiple simultaneous first failures on the same slot may have different birth epochs.
    t=np.full(len(tasks),stop,np.int64)
    old=np.zeros_like(added)
    fresh=np.zeros_like(added)
    for r in rows:
        np.minimum.at(t,r['slot'],r['terminal'])
    for r in rows:
        same=r['terminal']==t[r['slot']]
        old[r['slot'][same&(r['birth']<split)]]=True
        fresh[r['slot'][same&(r['birth']>=split)]]=True
    assert (t[added]>=split).all() and (t[added]<stop).all() and not (added&~(old|fresh)).any()
    return dict(added=mask_info(added,tasks),prior_only=mask_info(added&old&~fresh,tasks),
                new_only=mask_info(added&fresh&~old,tasks),tied=mask_info(added&old&fresh,tasks))


def run(root):
    import torch
    from grow_novel import history,audit,inputs,rows_for,EPOCH
    from state_risk import digest
    torch.set_num_threads(2)
    tasks,_,p,_=inputs(root)
    sources={}
    prior={}
    for m in ORDER:
        prior[m],hist=history(root,m,tasks)
        src=Path(f'newSlots65{m}u7000.json')
        assert hist==json.loads(src.read_bytes())['history']
        sources[m]=digest(src)
    allowed=~np.logical_or.reduce(list(prior.values()))
    arm={}
    shared={k:[] for k in ('64','65','64_full','65_full','added')}
    for m in ORDER:
        d,h=audit(m,7000)
        expected=json.loads(Path(f'newSlots65{m}u7000.json').read_bytes())
        assert expected['source']==h and expected['stem']==d['stem']
        rows=rows_for(root,d,p,(68,69))
        record=arm[m]={}
        for k in ('64','65','64_full','65_full'):
            stage=int(k[:2])-58
            record[k],mask,bad=table(rows,allowed,tasks,stage*EPOCH,k.endswith('full'))
            shared[k].append(mask)
            if not k.endswith('full'):
                assert mask_info(prior[m]|bad,tasks)==expected['windows'][stage-1]['through']
                if stage==7:assert mask_info(bad&~prior[m],tasks)==expected['full']['novel']
        a,b=shared['64'][-1],shared['65'][-1]
        assert not (a&~b).any()
        record['crossing']=boundary(rows,b&~a,tasks,6*EPOCH,7*EPOCH)
        shared['added'].append(b&~a)
        del rows
    return dict(order=list(ORDER),inputs=sources,prior={m:mask_info(v,tasks) for m,v in prior.items()},
                eligible=mask_info(allowed,tasks),arm=arm,
                intersections={k:cells(v,allowed,tasks) for k,v in shared.items()})


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

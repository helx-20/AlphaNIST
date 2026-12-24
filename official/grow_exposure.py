"""Match exposures analytically on the eligible starts in the same training intervals."""
import json
from pathlib import Path
import sys
import numpy as np
from grow_common import ORDER,mask_info


def missed(n,take,hits):
    # Probability that none of k distinct failed starts survives a simple random subsample.
    # Using the falling factorial of k avoids representing enormous binomials.
    k=int(hits.max(initial=0))
    assert 0<=take<=n and hits.dtype.kind in 'iu' and (hits>=0).all() and k<=n
    i=np.arange(k,dtype=np.float64)
    weights=np.maximum(n-take-i,0)/(n-i)
    return np.concatenate(([1.],np.cumprod(weights)))[hits]


def counts(rows,allowed,tasks,length,epochs=7):
    """Each reset contributes once. All copies are retained or dropped with their origin."""
    size=len(tasks)
    assert allowed.dtype==np.bool_ and size==len(allowed) and (tasks>=0).all() and (tasks<5).all()
    stop=length*epochs
    for r in rows:
        assert np.array_equal(r['when'][r['where']],r['birth'])
        assert np.array_equal(r['slots'][r['where']],r['slot'])
    data={}
    for j in range(epochs):
        start=j*length
        end=min(start+length,stop-349)
        # At each intermediate endpoint remove only its own final 349 birth steps.
        for gpu,r in enumerate(rows):
            lo,hi=np.searchsorted(r['when'],[start,end])
            ix=r['slots'][lo:hi]
            ok=allowed[ix]
            roots=np.unique(r['where'][(r['birth']>=start)&(r['birth']<end)])
            assert (lo<=roots).all() and (roots<hi).all()
            losses=r['slots'][roots]
            draws=np.bincount(tasks[ix[ok]],minlength=5)
            hits=np.bincount(losses[allowed[losses]],minlength=size)
            assert np.all(hits<=np.bincount(ix[ok],minlength=size))
            data[j,gpu]=(draws,hits.astype(np.int32))
    return data


def compare(stats,tasks,allowed,grouped):
    assert len(stats)==3 and all(set(a)==set(stats[0]) for a in stats)
    missing=np.ones((3,len(tasks)))
    totals=np.zeros(3,np.int64)
    per_task=np.zeros(5,np.int64)
    kept=0
    for tag in sorted(stats[0]):
        size=np.stack([s[tag][0] for s in stats])
        totals+=size.sum(axis=1)
        scaled=size if grouped else size.sum(axis=1,keepdims=True)
        limit=scaled.min(axis=0)
        kept+=int(limit.sum())
        if grouped:
            per_task+=limit
            for k,n in enumerate(limit):
                mask=tasks==k
                for i,s in enumerate(stats):
                    missing[i,mask]*=missed(scaled[i,k],n,s[tag][1][mask])
        else:
            for i,s in enumerate(stats):
                missing[i]*=missed(scaled[i,0],limit[0],s[tag][1])
    assert kept<=min(totals) and (missing[:,~allowed]==1).all()
    expected=1.-missing
    by_task=np.stack([expected[:,tasks==k].sum(1) for k in range(5)],axis=1)
    assert np.allclose(expected.sum(1),by_task.sum(1))
    result=dict(count=kept,all_draws=totals.tolist(),expected=expected.sum(1).tolist(),by_task=by_task.tolist())
    if grouped:
        assert sum(per_task)==kept
        result.update(per_task=per_task.tolist())
    return result


def main(root):
    import torch
    from grow_novel import history,audit,inputs,rows_for,EPOCH
    from state_risk import digest
    torch.set_num_threads(2)
    source=Path('common65.json')
    raw=json.loads(source.read_bytes())
    tasks,_,p,_=inputs(root)
    allowed=~np.logical_or.reduce([history(root,m,tasks)[0] for m in ORDER])
    assert mask_info(allowed,tasks)==raw['eligible'] and raw['order']==list(ORDER)
    stats={6:[],7:[]}
    for m in ORDER:
        d,proof=audit(m,7000)
        assert digest(Path(f'newSlots65{m}u7000.json'))==raw['inputs'][m]
        rows=rows_for(root,d,p,(68,69))
        for n in stats:
            data=counts(rows,allowed,tasks,EPOCH,n)
            published=raw['arm'][m][str(58+n)+'_full']
            assert np.array_equal(sum(v[0] for v in data.values()),published['draws_by_task'])
            seen=np.logical_or.reduce([v[1]>0 for v in data.values()])
            assert mask_info(seen,tasks)==published['failed']
            stats[n].append(data)
        del rows
    tables={str(58+n):{kind:compare(lst,tasks,allowed,kind=='task')
                       for kind in ('joint','task')} for n,lst in stats.items()}
    return dict(order=ORDER,matched=tables,source=digest(source))


if __name__=='__main__':
    print(json.dumps(main(Path(sys.argv[1])),indent=2,allow_nan=False))

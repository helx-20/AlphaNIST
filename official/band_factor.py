"""Separate refreshed risk ranking from local failure history on later uniform PPO starts.

The four estimator cells share a common past, a square-root proposal and a common future.
No identifiers of tasks or test observations enter the estimators.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from global_prior import BANDS, STRENGTH, bands
from duration_forward import TAIL, advance, mix, window
from uniform_budget import lengths, match, moments, rates
from uniform_transfer import tails, span

CELLS=('fixed_band','live_band','fixed_local','live_local')
REFS=('uniform','fixed_recorded','live_recorded')
MODES=('exclusive','inclusive')
PAIRS=('ranking','ranking_local','history','history_live','interaction')
FIELDS=('top1','top10','raw','ess','brier')


def estimates(order,evidence,exclusive):
    """A slot's own observations enter its local count once. Also expose an unexcluded control."""
    assert evidence.shape==(6,len(order)) and np.isfinite(evidence).all() and evidence.min()>=0
    n,k,w,f=evidence[:4]
    assert np.all(k<=n) and np.all(f<=w) and np.array_equal(n>0,w>0)
    assert np.array_equal(k>0,f>0)
    group=bands(order)
    def sumby(a):
        return np.bincount(group,weights=a,minlength=BANDS)[group]
    if exclusive:
        mass=sumby(w)-w
        bad=sumby(f)-f
        count=sumby((w>0).astype(float))-(w>0)
        usable=count>0
        assert (mass[usable]>0).all()
        # No rounded positive residual may turn an empty group into an observation.
        mass=np.where(usable,mass,w.sum()-w)
        bad=np.where(usable,bad,f.sum()-f)
    else:
        mass=sumby(w)
        usable=mass>0
        bad=np.where(usable,sumby(f),f.sum())
        mass=np.where(usable,mass,w.sum())
    assert np.all(mass>0) and np.all(bad>=-1.e-8) and np.all(bad<=mass+1.e-8)
    prior=np.clip(bad/mass,0.,1.)
    local=(k+STRENGTH*prior)/(n+STRENGTH)
    assert local.min()>=0 and local.max()<=1+1.e-12
    return prior,local,int((~usable).sum())


def cells(original,live,history,exclusive):
    a,b,i=estimates(original,history,exclusive)
    c,d,j=estimates(live,history,exclusive)
    return dict(zip(CELLS,(a,c,b,d),strict=True)),dict(fixed=i,live=j)


def contrast(rows):
    def values(r):
        t=r['rates']['per_10k']
        return np.array([r['top1'],r['top10'],t[0],t[3],r['brier']])
    a,b,c,d=(values(rows[k]) for k in CELLS)
    y=np.stack([b-a,d-c,c-a,d-b,(d-c)-(b-a)])
    np.testing.assert_allclose(y[4],y[3]-y[2],atol=1.e-11,rtol=0)
    return {k:dict(zip(FIELDS,v.tolist(),strict=True)) for k,v in zip(PAIRS,y,strict=True)}


def sha(z):
    return hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()


def measure(h,p,q,pred=None):
    """Ratio estimates on the same actual slot-uniform starts. Scale to their observed cost."""
    u,s,t,cost=h
    bad=s+t
    total=bad@p
    assert total>0 and u@p>0
    keep=tails(q,p)
    top=keep@(p*bad)/total
    assert 0<=top[0]<=top[1]<=1.+1.e-12
    r=rates(match(moments(p,q,h[:3],cost),cost.sum()))
    v=dict(q=sha(q),top1=float(top[0]),top10=float(top[1]),rates=r)
    if pred is not None:
        # The training risk target is the union of safety failure and pure timeout.
        assert pred.shape==p.shape and pred.min()>=0 and pred.max()<=1.+1.e-10
        loss=bad*(1-pred)**2+(u-bad)*pred**2
        v.update(brier=float((loss@p)/(u@p)),mean=float(((u*pred)@p)/(u@p)))
    return v


def compare(h,p,original,live,evidence):
    refs={k:measure(h,p,q) for k,q in zip(REFS,(np.full_like(p,1./len(p)),original,live),strict=True)}
    out={}
    for mode in MODES:
        scores,empty=cells(original,live,evidence,mode=='exclusive')
        rows={k:measure(h,p,mix(pred),pred) for k,pred in scores.items()}
        out[mode]=dict(cells=rows,deltas=contrast(rows),fallback=empty)
        for r in rows.values():
            assert abs(r['rates']['totals'][3]-h[3].sum())<1.e-5
    return dict(controls=refs,modes=out,counts=h.sum(1).tolist(),
                target_failure=float(((h[1]+h[2])@p)/(h[0]@p)))


def segment(held,seen,cut,end):
    """On each rank, skip consumed reset variates even if their time is later on the uniform run."""
    assert 0<=cut<end-TAIL
    assert len(held)==len(seen)==2
    data=[]
    logs=[]
    for tape,other in zip(held,seen,strict=True):
        stop=int(np.searchsorted(other['when'],cut,side='right'))
        a,b,l=span(tape['when'],cut+1,end-TAIL,stop)
        assert a<=b and a-l>=0
        if a<b:
            assert a>=stop and tape['when'][a]>cut and tape['when'][b-1]+TAIL<=end
        data.append({k:v[a:b] for k,v in tape.items()})
        logs.append(dict(prior=stop,first=l,begin=a,end=b,excluded=a-l))
    assert sum(r['end']-r['begin'] for r in logs)>0
    return data,logs


def compute(folder,n):
    import torch
    from catalog_memory import HALF, calendar
    from duration_forward import load_data
    from uniform_transfer import BANK, OFFICIAL, SEEDS, WIDTH, CONTROL, law, inspect, inputs, digest
    torch.set_num_threads(2)
    assert n in (36,5000)
    _,_,p,q=inputs(folder)
    cohort=folder/f'cohort63{n}flowplain.json'
    ref=json.loads(cohort.read_bytes())
    seen,edges,versions=load_data(folder,n,p,q,ref)
    assert np.array_equal(q,versions[0])
    name=f'SearchFlatplainS66U{n}'
    path=folder/(name+'.json')
    meta=json.loads(path.read_bytes())
    assert meta['stem']==name and meta['updates']==n and meta['start']==OFFICIAL and meta['arm']=='control'
    assert meta['log']==digest(path.with_suffix('.log')) and not meta['solver_faults']
    donor=f'SearchFlowplainS66U{n}'
    source=folder/(donor+'.json')
    assert digest(source)==ref['source']
    records=json.loads(source.read_bytes())['ranks']
    held=[]
    paired=[]
    for seed,row,entry in zip(SEEDS,meta['ranks'],records,strict=True):
        x=inspect(folder,name,'control',seed,row,p,q,32*n,True)
        base=folder/'target20'/'search'
        filename=f'control-{seed}.pt'
        _,_,_,u=law(base/name/filename,row['record'],seed,CONTROL,n,q)
        e,t,offsets,v=law(base/donor/filename,entry['record'],seed,'flowplain',n,q)
        L=min(len(u),len(v))
        assert e==edges and np.array_equal(t,versions)
        assert L>max(offsets) and np.array_equal(u[:L],v[:L])
        paired.append(dict(seed=seed,common=L,offsets=offsets[1:]))
        length=lengths(x['at'],x['finish'],x['where'],WIDTH,n*32)
        y=np.zeros(len(length),dtype=np.int8)
        y[x['where']]=2-x['safety']
        assert np.count_nonzero(y)==row['raw_failures'] and np.all(length[y==2]==TAIL)
        held.append(dict(when=x['when'],slots=x['slots'],length=length,y=y))
        del x,u,v
    history=np.zeros((6,len(q)))
    last=0
    used=0
    out=[]
    # Keep the original history decay calendar; only test laws made at the two actual refits.
    assert set(edges)<=set(calendar(n))
    for cut in calendar(n):
        if cut>edges[-1] or cut+TAIL>32*n:
            break
        history,added=advance(history,seen,edges,versions,last,cut,HALF)
        last=cut
        used+=added
        if cut not in edges:
            continue
        idx=edges.index(cut)+1
        end=(edges+[32*n])[idx]
        if cut+TAIL>=end:
            continue
        assert used==sum(np.searchsorted(r['when'],cut-TAIL,side='right') for r in seen)
        future,bounds=segment(held,seen,cut,end)
        assert [r['prior'] for r in bounds]==[z['offsets'][idx-1] for z in paired]
        h=window(future,cut+1,end-TAIL,len(p))
        assert h[0].sum()==sum(r['end']-r['begin'] for r in bounds)
        out.append(dict(cut=cut,end=end,last_used=cut-TAIL,history=used,bounds=bounds,
                        history_digest=sha(history),**compare(h,p,q,versions[idx],history)))
    assert len(out)==(2 if n==5000 else 1)
    return dict(budget=n,audits={donor:digest(source),name:digest(path)},cohort=digest(cohort),parent=OFFICIAL,
                bank=BANK,paired=paired,bands=BANDS,strength=STRENGTH,half=HALF,tail=TAIL,windows=out)


if __name__=='__main__':
    print(json.dumps(compute(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

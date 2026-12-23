"""Forward estimates for initial-state proposals using completed training episodes only.

PPO, the held policy and recorded durations do not change in this calculation.
The candidate rule itself never receives a task identifier or a target weight.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from global_prior import BANDS, STRENGTH, bands, risk, smooth

LAWS=('uniform','actual','static','updated','duration')
FIELDS=('all','unsafe','timeout')
TAG='flowplain'
TAIL=350


def prior(order,evidence):
    """A common band prior for failure probability and mean duration, plus local history."""
    n=len(order)
    assert evidence.shape==(6,n) and evidence.min()>=0 and np.isfinite(evidence).all()
    visits,bad,mass,failed,time,corrected=evidence
    for x,y in [(visits,time),(mass,corrected)]:
        assert np.all(y+1.e-8>=x) and np.all(y<=TAIL*x+1.e-8)
    assert mass.sum()>0
    f,_=risk(order,visits,bad,mass,failed)
    g=bands(order)
    total=lambda v:np.bincount(g,weights=v,minlength=BANDS)
    den=total(mass)
    assert np.all(den[g]>0), 'unseen band, would require original classifier probabilities'
    avg=np.divide(total(corrected),den,out=np.full(BANDS,corrected.sum()/mass.sum()),where=den>0)
    length=(time+STRENGTH*avg[g])/(visits+STRENGTH)
    assert length.min()>=1.-1.e-8 and length.max()<=TAIL+1.e-8
    return f,length


def mix(score):
    v=smooth(score)
    q=.5/len(v)+.5*v/v.sum()
    assert q.min()>=.5/len(v) and abs(q.sum()-1)<1.e-10
    return q


def candidates(initial,live,evidence):
    """Only the ordering is needed for grouping. The logged q is monotone in its risk."""
    n=len(initial)
    queries=dict(uniform=np.full(n,1./n),actual=live)
    if not np.any(evidence):
        # All proposals share the actual first table until the first update.
        queries.update(static=live,updated=live,duration=live)
    else:
        fixed,_=prior(initial,evidence)
        fresh,length=prior(live,evidence)
        queries.update(static=mix(fixed),updated=mix(fresh),duration=mix(fresh/length))
    assert tuple(queries)==LAWS
    return queries


def window(data,lo,hi,n):
    """Intervals are inclusive. Data are aligned by initial draw, one terminal per draw."""
    out=np.zeros((4,n),dtype=np.int64)
    assert 0<=lo<=hi
    for row in data:
        a,b=np.searchsorted(row['when'],[lo,hi+1])
        sl=row['slots'][a:b]
        t=row['length'][a:b]
        y=row['y'][a:b]
        assert np.all((t>0)&(t<=TAIL)) and np.all(t[y==2]==TAIL)
        for j,v in enumerate((sl,sl[y==1],sl[y==2])):
            out[j]+=np.bincount(v,minlength=n)
        out[3]+=np.bincount(sl,weights=t,minlength=n).astype(np.int64)
    assert np.all(out[0]>=out[1]+out[2])
    return out


def advance(history,data,edges,tables,left,right,half):
    """Add only newly mature starts. Reset on an update tick still uses the prior law."""
    assert 0<=left<right-TAIL and half>0
    lo=left-TAIL+1 if left else 0
    stop=right-TAIL+1
    out=history*2.**(-(right-left)/half)
    assert len(edges)+1==len(tables)
    count=0
    for j,(a,b) in enumerate(zip([0,*[v+1 for v in edges]],edges+[right],strict=True)):
        l,r=max(lo,a),min(b,stop-1)
        if l>r:
            continue
        q=tables[j]
        h,s,t,d=window(data,l,r,len(q))
        w=1./(len(q)*q)
        out+=np.stack([h,s+t,w*h,w*(s+t),d,w*d])
        count+=int(h.sum())
    assert count==sum(int(np.searchsorted(v['when'],stop)-np.searchsorted(v['when'],lo)) for v in data)
    return out,count


def totals(h,p,observed,q):
    """Scale each interval to its own actual step budget. Keep numerator and both moments."""
    starts,safe,late,cost=h
    assert starts.sum()>0 and np.all(cost>=starts) and np.all(cost<=TAIL*starts)
    assert np.all(starts>=safe+late) and h.min()>=0
    for v in (p,observed,q):
        assert len(v)==len(starts) and v.min()>0 and abs(v.sum()-1)<1.e-10
    change=q/observed
    w=p/q
    c=cost.sum()/(cost@change)
    raw=change*c
    first=raw*w
    second=first*w
    failures=np.stack([safe+late,safe,late])
    x=np.stack([raw,first,second])
    data=x@np.vstack([failures,starts,cost]).T
    assert abs(data[0,-1]-cost.sum())<1.e-5
    return data


def report(data):
    assert data.shape==(3,5) and np.isfinite(data).all() and data.min()>=0
    np.testing.assert_allclose(data[:,0],data[:,1]+data[:,2],rtol=1.e-10,atol=1.e-8)
    raw,a,b=data
    ess=np.divide(a*a,b,out=np.zeros(5),where=b>0)
    assert np.all(ess<=raw+1.e-5)
    assert raw[0]<=raw[3]+1.e-5 and raw[3]>0 and raw[4]>=raw[3]-1.e-5
    return dict(moments=data.tolist(),length=raw[4]/raw[3],step_ess=ess[4]/raw[4],
                raw_per_10k=(raw[:3]*1.e4/raw[4]).tolist(),
                effective_per_10k=(ess[:3]*1.e4/raw[4]).tolist(),
                effective_per_10k_draws=(ess[:3]*1.e4/raw[3]).tolist())


def load_data(folder,n,p,q,cohort):
    from uniform_transfer import SEEDS, WIDTH, BANK, OFFICIAL, law, inspect, digest
    from uniform_budget import lengths
    name=f'SearchFlowplainS66U{n}'
    path=folder/(name+'.json')
    meta=json.loads(path.read_bytes())
    assert meta['stem']==name and meta['updates']==n and meta['start']==OFFICIAL and meta['arm']=='control'
    assert meta['log']==digest(path.with_suffix('.log')) and not meta['solver_faults']
    assert digest(path)==cohort['source'] and cohort['method']==TAG and cohort['steps']==n*32*WIDTH*2
    data=[]
    for seed,row in zip(SEEDS,meta['ranks'],strict=True):
        x=inspect(folder,name,'control',seed,row,p,q,n*32,False)
        source=folder/'target20'/'search'/name/f'control-{seed}.pt'
        e,t,_,_=law(source,row['record'],seed,TAG,n,q)
        if data:
            assert np.array_equal(t,tables) and e==edges
        else:
            edges,tables=e,t
        length=lengths(x['at'],x['finish'],x['where'],WIDTH,n*32)
        y=np.zeros(len(length),dtype=np.int8)
        y[x['where']]=2-x['safety']
        assert np.count_nonzero(y)==row['raw_failures'] and (length[y==2]==TAIL).all()
        data.append(dict(when=x['when'],slots=x['slots'],length=length,y=y))
        del x
    return data,edges,tables


def run(folder,n):
    import torch
    from uniform_transfer import inputs, OFFICIAL, BANK, digest
    from catalog_memory import HALF, calendar
    torch.set_num_threads(2)
    assert n in (36,5000)
    source=folder/f'cohort63{n}{TAG}.json'
    ref=json.loads(source.read_bytes())
    _,_,p,initial=inputs(folder)
    data,edges,tables=load_data(folder,n,p,initial,ref)
    ends=list(calendar(n))
    assert set(edges)<=set(ends)
    changes=iter(ends)
    todo=next(changes)
    history=np.zeros((6,len(p)))
    previous=0
    windows={}
    for i,row in enumerate(ref['windows']):
        w=row['resolved']
        lo,hi=w['first_birth'],w['last_birth']
        assert (lo,hi)==((0,n*32-TAIL) if n==36 else (i*32000+int(i>0),(i+1)*32000-TAIL))
        pieces=[]
        sums={m:np.zeros((3,5)) for m in LAWS}
        starts=0
        while lo<=hi:
            end=min(hi,todo)
            added=0
            if lo and previous<lo-1:
                assert lo-1 in ends
                history,added=advance(history,data,edges,tables,previous,lo-1,HALF)
                previous=lo-1
            j=int(np.searchsorted(edges,lo))
            assert j==np.searchsorted(edges,end)
            assert previous==(lo-1 if lo else 0) and (previous==0 or previous in ends)
            observed=tables[j]
            q=candidates(initial,observed,history)
            h=window(data,lo,end,len(p))
            starts+=int(h[0].sum())
            result={}
            for m,r in q.items():
                a=totals(h,p,observed,r)
                sums[m]+=a
                result[m]=dict(sha=sha256(r.astype('<f8').tobytes()).hexdigest(),values=a.tolist())
            if j==0:
                assert np.array_equal(q['static'],q['updated'])
            pieces.append(dict(lo=lo,hi=end,version=j,last_used=previous-TAIL if previous else None,
                               added=added,counts=h.sum(1).tolist(),proposals=result))
            lo=end+1
            if end==todo:
                todo=next(changes,n*32)
        if hi+TAIL==todo:
            todo=next(changes,n*32)
        assert starts==w['starts']
        np.testing.assert_allclose(sums['actual'][0,:4],[w['paths'],w['safety'],w['timeout'],starts],
                                   rtol=0,atol=1.e-7)
        windows[str(55+i) if n==5000 else 'pilot']=dict(blocks=pieces,methods={m:report(x) for m,x in sums.items()})
    assert len(windows)==(5 if n==5000 else 1)
    front=[b['lo']-1 for w in windows.values() for b in w['blocks'] if b['lo']]
    assert front==[t for t in ends if t<n*32-TAIL]
    return dict(method=TAG,seed=66,parent=OFFICIAL,bank=BANK,budget=n,audit=ref['source'],cohort=digest(source),
                strength=STRENGTH,bands=BANDS,half=HALF,tail=TAIL,order=list(LAWS),columns=[*FIELDS,'draws','steps'],
                windows=windows)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

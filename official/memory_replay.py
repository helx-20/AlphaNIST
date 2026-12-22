"""Replay delayed reset probabilities on two completed replication training streams.

Keep past observations and their policy fixed. Reweight the next fully observed
starts to compare allocations and their failure-weight concentration per step.
No sampling changes are applied to policy actions or to the held-out evaluator.
"""
import json
from pathlib import Path
import sys

import numpy as np

from state_risk import digest, load

REPORTS={
    'history':('confirmHistory45','96ceb33e410f14894749a2872b585fc3b0eff3007bf770b0420f0406f0754bcc'),
    'long':('confirmMemory53','ab4368310e7c2952ad8c2e80a98f3b09307cf17167551bba6bfc140f06e8d0c7')}
SPAN,CAP,END=1600,350,32000
STARTS=np.r_[0,SPAN*np.arange(1,20)+CAP]


def proposal(cells,h,strength=32,*,by_type=False,variable=False):
    """Match the training smoothing and the 50% uniform component."""
    assert cells.ndim==1 and h.shape==(len(cells),3)
    assert (cells>=0).all() and (cells<35).all() and strength>0
    task=cells%5
    size=np.bincount(task,minlength=5)
    assert size.min()>0
    cost,seen,failed=h.T
    assert (cost>=seen).all() and (seen>=failed).all() and (failed>=0).all()
    def totals(g):
        return [np.bincount(g,weights=x)[g] for x in (cost,seen,failed)]
    L,N,F=totals(task)
    f=(F+1)/(N+100)
    l=(L+640)/(N+10)
    if by_type:
        L,N,F=totals(cells)
        f=(F+32*f)/(N+32)
        l=(L+32*l)/(N+32)
    rate=(failed+strength*f)/(seen+strength)
    length=(cost+strength*l)/(seen+strength)
    y=rate*(1-rate) if variable else rate
    score=np.sqrt(y/length)
    q=.1/size[task]+.1*score/np.bincount(task,weights=score)[task]
    np.testing.assert_allclose(np.bincount(task,weights=q),.2,rtol=0,atol=1e-12)
    assert (q>=.1/size[task]).all()
    return q


def laws(cells,short,long,cumulative):
    """Swap time weights and effective exposure without leaking current outcomes."""
    ratio=float(short[:,1].sum()/long[:,1].sum())
    assert 0<ratio<=1
    return dict(ordinary=.2/np.bincount(cells%5)[cells%5],
                history=proposal(cells,short),long=proposal(cells,long),
                equal_total=proposal(cells,long*ratio),boost=proposal(cells,short/ratio),
                cumulative=proposal(cells,cumulative),
                weak=proposal(cells,long,8),stronger=proposal(cells,long,128),
                cell300=proposal(cells,short,by_type=True,variable=True),
                cell900=proposal(cells,long,by_type=True,variable=True),
                type900=proposal(cells,long,by_type=True)),ratio


def metrics(p,q0,q,counts):
    """Scale an alternative to the actual exposure of this worker and period."""
    cost,done,bad=counts.T
    assert (cost>=done).all() and (done>=bad).all() and (bad>=0).all()
    assert np.all((q0>0)&(q>0)&(p>0)) and cost.sum()>0
    r=q/q0
    w=p/q
    scale=cost.sum()/(cost@r)
    raw=scale*(bad@r)
    mass=scale*(bad@(r*w))
    square=scale*(bad@(r*w*w))
    return np.array([scale*(done@r),raw,mass,square])


def estimates(totals):
    starts,failures,mass,square=totals
    assert square>=0
    if not square:
        assert mass==0
    ess=mass*mass/square if square else 0.
    assert ess<=failures+1e-7
    return dict(starts=float(starts),failures=float(failures),mass=float(mass),
                square=float(square),ess=float(ess))


def aggregate(parts):
    assert parts and len(set(tuple(d['laws']) for d in parts))==1
    n=sum(d['windows'] for d in parts)
    rows={}
    for k in parts[0]['laws']:
        xs=[d['laws'][k] for d in parts]
        total=[sum(z[field] for z in xs) for field in ('starts','failures','mass','square')]
        row=estimates(total)
        for field in ('tv300','tv900','near_assembly','near_grasp'):
            row[field]=float(sum(z[field]*d['windows'] for z,d in zip(xs,parts,strict=True))/n)
        rows[k]=row
    for v in rows.values():
        for f in ('ess','failures'):
            v[f+'_vs_uniform']=v[f]/rows['ordinary'][f]
    return dict(windows=n,steps=sum(d['steps'] for d in parts),laws=rows)


def group(slots,length,result,n):
    cost=np.bincount(slots,length,minlength=n)
    seen=np.bincount(slots,minlength=n)
    failed=np.bincount(slots,result>=2,minlength=n)
    assert len(slots)>0 and (result>0).all() and (result<=3).all()
    assert (length>0).all() and (length<=CAP).all()
    return np.stack((cost,seen,failed),axis=1)

def worker(name,ref,raw):
    assert raw['seed']==ref['seed'] and raw['ticks']==END and raw['bank']==ref['bank']
    log=raw['draw_summary']
    cells=raw['slots']['cells'].numpy().astype(np.int64)
    assert len(cells)==8192 and log.get('proposal','history')==name
    assert log.get('half',300*32)==(300 if name=='history' else 900)*32
    assert log.get('mix',.5)==.5 and np.array_equal(log['boundaries'],STARTS)
    actual=log['laws'].numpy()
    end,_,slot,length,result,bits,_=log['rows'].numpy().T
    start=end-length
    assert (start>=0).all() and (end<=END).all() and len(slot)==log['total']
    assert np.count_nonzero(result==0)==4096 and length.sum()==4096*END
    version=np.searchsorted(STARTS,start,side='right')-1
    np.testing.assert_array_equal(np.bincount(version),[z['starts'] for z in ref['history']])
    p=.2/np.bincount(cells%5)[cells%5]
    np.testing.assert_allclose(actual[0],p,rtol=0,atol=1e-15)
    np.testing.assert_array_equal((p[slot]/actual[version,slot]).astype(np.float32),
                                  bits.view(np.float32))
    hist=[np.zeros((len(cells),3)) for _ in range(3)]
    parts=[]
    series=[]
    for j,first in enumerate(STARTS[1:],1):
        closed=(start>=(j-1)*SPAN)&(start<j*SPAN)
        assert np.max(end[closed])<first
        past=group(slot[closed],length[closed],result[closed],len(p))
        for h,decay in zip(hist,[2**(-50/300),2**(-50/900),1.],strict=True):
            h*=decay
            h+=past
        choices,ratio=laws(cells,*hist)
        np.testing.assert_allclose(choices[name],actual[j],rtol=1e-12,atol=1e-15)
        # Include every draw with a complete possible 350-step follow-up.
        mask=(version==j)&(start<=END-CAP)
        assert start[mask].min()>=first
        obs=group(slot[mask],length[mask],result[mask],len(p))
        rows={}
        for k,q in choices.items():
            row=estimates(metrics(p,actual[j],q,obs))
            def tv(other):
                return float(.5*np.abs(choices[other]-q).sum())
            row.update(tv300=tv('history'),tv900=tv('long'),
                       near_assembly=float(q[cells//5==2].sum()),
                       near_grasp=float(q[cells//5==6].sum()))
            rows[k]=row
        assert abs(rows[name]['failures']-obs[:,2].sum())<1e-7
        parts.append(dict(windows=1,steps=int(obs[:,0].sum()),laws=rows))
        series.append(dict(first=int(first),ratio=ratio,done=int(obs[:,1].sum()),
                           steps=int(obs[:,0].sum()),failed=int(obs[:,2].sum()),
                           tv=rows['long']['tv300'],scaled_vs_300=rows['equal_total']['tv300'],
                           scaled_vs_900=rows['equal_total']['tv900']))
    keep=(start>=STARTS[1])&(start<=END-CAP)
    assert keep.sum()==sum(r['done'] for r in series)
    assert length[keep].sum()==sum(r['steps'] for r in series)
    return dict(seed=raw['seed'],record=ref['record'],series=series,**aggregate(parts))


def run(root):
    out={}
    for name,(stem,sha) in REPORTS.items():
        path=Path(stem+'.json')
        assert digest(path)==sha
        data=json.loads(path.read_text())
        assert data['plan']['method']==name
        workers=[]
        for i,first in enumerate(data['plan']['first_seeds'],1):
            r=data['training']['m'+str(i)]
            assert r['name']==name and r['total']['steps']==262144000
            for seed,ref in zip((first,first+1),r['ranks'],strict=True):
                assert seed==ref['seed']
                f=root/'target20'/'search'/r['stem']/f'control-{seed}.pt'
                assert digest(f)==ref['record']
                workers.append(worker(name,ref,load(f)))
        assert len(workers)==4 and len({x['seed'] for x in workers})==4
        out[name]=dict(input=sha,ranks=workers,**aggregate(workers))
    out['both']=aggregate(list(out.values()))
    return out


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

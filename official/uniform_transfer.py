"""Compare archived reset distributions on the same later births of uniform PPO.

This diagnostic never opens the fixed test tables or feeds back into training.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from catalog_proof import schedule
from fixed_five import TASKS
from global_cohorts import SEEDS, SIZE, WIDTH, inspect
from pool_evidence import inputs
from pool_publish import BANK, OFFICIAL
from state_risk import digest, load

CONTROL='flatplain'
# The two fixed-risk methods use exactly the same law, represented once.
METHODS=('pooltree','flowplain','flowtree','histplain','histtree','histlight',CONTROL)
CUTS=(.01,.10)


def tails(q,p):
    """One fractional inclusion probability for all slots at the boundary, under target mass p."""
    assert p.ndim==q.ndim==1 and len(p)==len(q)>0
    for v in (p,q):
        assert v.min()>0 and np.isfinite(v).all() and abs(v.sum()-1)<1.e-10
    order=np.argsort(-q,kind='stable')
    c=p[order].cumsum()
    out=[]
    for cut in CUTS:
        edge=q[order[np.searchsorted(c,cut)]]
        above=q>edge
        boundary=q==edge
        mass=p[boundary].sum()
        fraction=(cut-p[above].sum())/mass
        assert -1.e-8<=fraction<=1+1.e-8
        keep=np.where(boundary,np.clip(fraction,0,1),above.astype(np.float64))
        assert abs(p@keep-cut)<1.e-10
        out.append(keep)
    assert (out[0]<=out[1]).all()
    return np.stack(out)


def version(edges,t):
    # The reset on the refit tick was already drawn.
    return int(np.searchsorted(edges,t,side='left'))


def span(when,first,last,floor):
    """Use only uniforms that no policy had consumed when its current table was built."""
    assert 0<=first<=last and floor>=0
    left,right=map(int,np.searchsorted(when,[first,last+1]))
    return min(max(floor,left),right),right,left


def law(path,stamp,seed,method,n,initial):
    assert digest(path)==stamp
    data=load(path)
    assert data['seed']==seed and data['bank']==BANK and data['ticks']==32*n
    d=data['draw_summary']
    assert d['tick']==32*n and d['seed']==760000+seed
    edges=d.get('after',[])
    if method in ('flowplain','flowtree'):
        assert edges==([512,1024] if n==36 else [64000,128000])
    else:
        assert edges==([] if method=='pooltree' else schedule(method,n))
    tables=d['versions'].numpy() if 'versions' in d else initial[None]
    assert tables.shape==(1+len(edges),SIZE) and tables.dtype==np.float64
    assert np.array_equal(tables[0],np.full(SIZE,1/SIZE) if method==CONTROL else initial)
    assert np.isfinite(tables).all() and tables.min()>=.5/SIZE
    assert np.allclose(tables.sum(1),1.,rtol=0,atol=1.e-10)
    offsets=list(d.get('reset_offset',[]))
    when=d['resets'][:,0].numpy()//WIDTH
    assert np.all(np.diff(when)>=0)
    assert np.searchsorted(when,edges,side='right').tolist()==offsets
    u=d['uniforms'].numpy()
    assert len(when)==len(u)==d['total']
    assert len(u)>WIDTH and u.dtype==np.float64
    if method==CONTROL:
        assert np.array_equal(np.floor(u*SIZE).astype(np.int64),d['resets'][:,1].numpy())
    return edges,np.array(tables,copy=True),[0,*offsets],u.copy()


def readings(folder,n,p,q):
    common={}
    donors={}
    sources={}
    tag=lambda m:f'Search{m.capitalize()}S66U{n}'
    for m in (CONTROL,*METHODS[:-1]):
        name=tag(m)
        f=folder/(name+'.json')
        report=json.loads(f.read_bytes())
        assert report['stem']==name and report['start']==OFFICIAL and report['updates']==n
        assert report['log']==digest(f.with_suffix('.log')) and not report['solver_faults']
        sources[m]=digest(f)
        arm=report['arm']
        assert arm==('control' if m.endswith('plain') else 'tree')
        dirs=folder/'target20'/'search'/name
        offsets=[]
        for seed,r in zip(SEEDS,report['ranks'],strict=True):
            edges,tables,bounds,u=law(dirs/f'{arm}-{seed}.pt',r['record'],seed,m,n,q)
            if seed==SEEDS[0]:
                clock=edges
                first=tables
            else:
                assert edges==clock and np.array_equal(first,tables)
            offsets.append(bounds)
            if m==CONTROL:
                obs=inspect(folder,name,arm,seed,r,p,q,32*n,True)
                assert len(np.unique(obs['where']))==len(obs['where'])
                common[seed]=(u,obs)
            else:
                control=common[seed][0]
                k=min(len(control),len(u))
                assert np.array_equal(control[:k],u[:k])
            del tables,u
        donors[m]=(clock,first,np.array(offsets,dtype=np.int64))
    return common,donors,sources


def batches(common,donors,first,last):
    """Align all methods on exactly the same complete uniform-control starts, within rank."""
    starts=sorted({first}|{t+1 for edges,_,_ in donors.values() for t in edges if first<=t<last})
    for lo,nxt in zip(starts,starts[1:]+[last+1],strict=True):
        hi=nxt-1
        j={k:version(t,lo) for k,(t,_,_) in donors.items()}
        assert all(version(t,hi)==j[k] for k,(t,_,_) in donors.items())
        cuts=np.stack([offset[:,j[k]] for k,(_,_,offset) in donors.items()]).max(0)
        ranks=[]
        hist=np.zeros((3,SIZE),dtype=np.int64)
        for i,s in enumerate(SEEDS):
            row=common[s][1]
            a,b,base=span(row['when'],lo,hi,int(cuts[i]))
            ranks.append(dict(seed=s,prior=int(cuts[i]),begin=a,end=b,dropped=a-base))
            idx=row['where']
            mask=(idx>=a)&(idx<b)
            assert np.all(row['birth'][mask]>=lo) and np.all(row['birth'][mask]<=hi)
            assert np.all(row['terminal'][mask]<last+350)
            hist[0]+=np.bincount(row['slots'][a:b],minlength=SIZE)
            for k in (1,2):
                hist[k]+=np.bincount(row['slot'][mask&(row['safety']==2-k)],minlength=SIZE)
        assert (hist[0]>=hist[1]+hist[2]).all()
        assert hist[0].sum()==sum(v['end']-v['begin'] for v in ranks)
        yield dict(first=lo,last=hi,ranks=ranks,versions=j),hist


def reduce(q,p,h,mask):
    # Rows are all resets, unsafe terminals and pure timeouts. Pilot fixtures may have zero in a stratum.
    assert h.shape==(3,len(q)) and mask.shape==(2,len(q)) and np.all(h>=0)
    assert np.all(h[1]+h[2]<=h[0])
    k=len(p)
    w=k*p
    v=k*q
    # Estimate E_q[F] via ratio weighting. The last row estimates E_q[(p F/q)^2].
    return np.stack([h@w,h@(mask[0]*w),h@(mask[1]*w),h@v,h@(w*w/v)])


def record(a,baseline):
    def sumrow(x):
        return np.array([x[1]+x[2],x[1],x[2]])
    def divide(x,y):
        return [float(i/j) if j else None for i,j in zip(x,y,strict=True)]
    assert a.shape==baseline.shape==(5,3) and np.isfinite(a).all() and a.min()>=0
    assert np.array_equal(a[0],baseline[0])
    assert np.all(a[1]<=a[2]+1.e-7) and np.all(a[2]<=a[0]+1.e-7)
    assert a[3,0]>0 and a[3,0]>=a[3,1:].sum()-1.e-7
    values=dict(details=a.tolist(),expected=(sumrow(a[3])/a[3,0]).tolist(),
                relative_second=divide(sumrow(a[4]),sumrow(baseline[4])))
    for l in (1,2):
        values['top'+str(round(CUTS[l-1]*100))]=divide(sumrow(a[l]),sumrow(a[0]))
    return values


def run(folder,n):
    assert n in (36,5000)
    task,_,p,q=inputs(folder)
    assert np.allclose(np.bincount(task,weights=p),.2,rtol=0,atol=1.e-10)
    common,donors,sources=readings(folder,n,p,q)
    ref=folder/f'cohort63{n}{CONTROL}.json'
    truth=json.loads(ref.read_bytes())
    assert truth['source']==sources[CONTROL] and truth['steps']==n*32*2*WIDTH and truth['method']==CONTROL
    windows={}
    cache={}
    for i,r in enumerate(truth['windows']):
        z=r['resolved']
        start,end=z['first_birth'],z['last_birth']
        if n==36:
            assert (start,end)==(0,n*32-350)
        else:
            assert (start,end)==(32000*i+int(i>0),32000*(i+1)-350)
        hist=np.zeros((3,SIZE),dtype=np.int64)
        sums={k:np.zeros((5,3)) for k in METHODS}
        audit=[]
        for d,h in batches(common,donors,start,end):
            audit.append(d)
            hist+=h
            for m in METHODS:
                j=d['versions'][m]
                dist=donors[m][1][j]
                if cache.get(m,(-1,None))[0]!=j:
                    cache[m]=(j,tails(dist,p))
                sums[m]+=reduce(dist,p,h,cache[m][1])
        count,safe,late=map(int,hist.sum(1))
        omitted=sum(t['dropped'] for d in audit for t in d['ranks'])
        assert count>0 and count+omitted==z['starts']
        if not omitted:
            assert safe==z['safety'] and late==z['timeout'] and safe+late==z['paths']
        records={m:record(sums[m],sums[CONTROL]) for m in METHODS}
        for field,cut in zip(('top1','top10'),CUTS,strict=True):
            for v in records[CONTROL][field]:
                assert v is None or abs(v-cut)<1.e-10
        assert abs(records[CONTROL]['expected'][0]-(safe+late)/count)<1.e-12
        windows[str(i+55) if n==5000 else 'pilot']=dict(
            first=start,last=end,starts=count,discarded=omitted,unsafe=safe,timeout=late,
            by_task=[np.bincount(task,weights=row).astype(np.int64).tolist() for row in hist],
            tally=sha256(hist.astype('<i8').tobytes()).hexdigest(),periods=audit,methods=records)
    assert len(windows)==(5 if n==5000 else 1)
    return dict(parent=OFFICIAL,bank=BANK,size=SIZE,budget=n,sources=sources,cohort=digest(ref),
                control=CONTROL,fields=['failure','safety','timeout'],tasks=list(TASKS),windows=windows)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==3
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

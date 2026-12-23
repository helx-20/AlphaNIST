"""Do later criticality updates locate failures on a separate uniform training trace?"""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

from flat_source import START,SEEDS,TABLE,law
from global_cohorts import inspect
from grow_source import PARENTS,parent_risk,check_law
from pool_catalog import score_table,SIZE,WIDTH
from pool_evidence import inputs
from pool_publish import BANK,REFERENCE
from state_risk import load,digest
from target_training import fingerprint
from uniform_budget import lengths,moments,rates
from uniform_transfer import tails,span,reduce,record

BASE='flatplain'
METHODS=('growplain','growtree')
STEPS={60:(512,1024,1536),7000:(64000,128000,192000)}
AGES=(58,60,62,64)


def windows(n):
    edges=STEPS[n]
    for j,(start,end) in enumerate(zip((0,*edges),(*edges,n*32),strict=True)):
        for duration in sorted({end-start, min(32000,end-start)}):
            first=start+int(start>0)
            last=start+duration-350
            assert 0<=first<=last<end and last+349<start+duration
            yield j,first,last


def audit(name,n):
    stem=f'Search{name.capitalize()}S68U{n}'
    path=Path(stem+'.json')
    d=json.loads(path.read_bytes())
    assert d['stem']==stem and d['updates']==n and d['ticks']==32*n and d['bank']==BANK
    assert d['method']==name and d['log']==digest(path.with_suffix('.log')) and not d['solver_faults']
    assert d['start']==(START if name==BASE else PARENTS[name]['actor'])
    assert d['arm']==('tree' if name=='growtree' else 'control')
    assert (d['entropy_on'],d['entropy_off'])==(STEPS[n][-1]//32,n-STEPS[n][-1]//32)
    assert d['reference']['sha']==REFERENCE
    return d,digest(path)


def donor(root,report,task,p):
    name=report['method']
    n=report['updates']
    initial=parent_risk(root,name,REFERENCE)
    scores=[initial['scores']]
    folder=root/'target20'/'search'/report['stem']
    parent=PARENTS[name]
    old=parent['model']
    for step,v in zip(STEPS[n],report['refresh'],strict=True):
        f=folder/f'risk-{step}.pt'
        assert v['fit']['at']==step and digest(f)==v['sha']
        update=load(f)
        assert json.loads(json.dumps(update['summary'],allow_nan=False))==v['fit'] and v['fit']['previous']==old
        assert fingerprint([update['scores']])==v['fit']['scores']
        old=v['fit']['current']
        scores.append(update['scores'])
    tables=[]
    stamps=[]
    for j,z in enumerate(scores):
        target,q=score_table(torch.from_numpy(task).long(),z)
        assert np.array_equal(p,target.numpy())
        if j==0:
            check_law(name,target,q,(target/q).float())
        tables.append(q)
        stamps.append(fingerprint([target,q]))
    assert len(stamps)==4
    return torch.stack(tables),stamps


def tape(root,report,j,tables,expected):
    seed=SEEDS[j]
    rank=report['ranks'][j]
    arm=report['arm']
    n=report['updates']
    f=root/'target20'/'search'/report['stem']/f'{arm}-{seed}.pt'
    assert digest(f)==rank['record']
    rec=load(f)
    assert rec['bank']==BANK and rec['seed']==rank['seed']==seed and rec['mode']==arm
    d=rec['draw_summary']
    assert d['seed']==760000+seed and d['tick']==n*32 and rec['ticks']==n*32
    assert torch.equal(d['versions'],tables)
    edges=list(STEPS[n]) if report['method']!=BASE else []
    assert d['after']==edges and len(tables)==len(edges)+1
    u=d['uniforms']
    assert u.shape==(d['total'],) and u.dtype==torch.float64 and (u>=0.).all() and (u<1.).all()
    assert rank['total_draws']==len(u)==len(d['resets'])
    common=len(u) if expected is None else min(len(expected),len(u))
    if expected is not None:
        assert torch.equal(u[:common],expected[:common])
    at=d['resets'][:,0].long()//WIDTH
    assert (at[1:]>=at[:-1]).all() and at[0]==0 and at[-1]<=n*32
    cuts=torch.searchsorted(at,torch.tensor(edges,dtype=torch.long),right=True).tolist()
    assert cuts==d['reset_offset']==rank['versions']
    ids=d['resets'][:,1]
    offsets=[0,*cuts,len(u)]
    for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True)):
        assert a<b
        if report['method']==BASE:
            assert torch.equal((u[a:b]*SIZE).long(),ids[a:b])
        else:
            cdf=tables[i].cumsum(0)
            cdf[-1]=1.
            assert torch.equal(torch.searchsorted(cdf,u[a:b],right=True),ids[a:b])
    return (u if expected is None else None),[0,*cuts],common


def tally(row,first,last,floor,size):
    a,b,base=span(row['when'],first,last,floor)
    mask=(row['where']>=a)&(row['where']<b)
    assert (row['birth'][mask]>=first).all() and (row['birth'][mask]<=last).all()
    assert (row['terminal'][mask]<=last+349).all()
    v=row['slots'][a:b]
    h=np.zeros((3,size),dtype=np.int64)
    h[0]=np.bincount(v,minlength=size)
    for k in (1,2):
        h[k]=np.bincount(row['slot'][mask&(row['safety']==2-k)],minlength=size)
    time=row['duration'][a:b]
    assert (time>=1).all() and (time<=350).all()
    cost=np.bincount(v,weights=time,minlength=size).astype(np.int64)
    assert h[0].sum()==b-a and (h[0]>=h[1]+h[2]).all()
    assert (cost>=h[0]).all() and cost.sum()==time.sum()
    return h,cost,dict(floor=floor,begin=a,end=b,dropped=a-base)


def summarize(p,q,h,duration,mask,base):
    z=reduce(q,p,h,mask)
    row=record(z,base)
    r=rates(moments(p,q,h,duration))
    assert abs(r['per_10k_draws'][0]/10000-row['expected'][0])<1.e-12
    assert abs(r['per_10k'][0]-r['per_10k'][1]-r['per_10k'][2])<1.e-9
    result={k:row[k] for k in ('top1','top10','expected','relative_second')}
    result.update({k:r[k] for k in ('length','per_10k','step_ess')})
    return result


def metrics(task,p,h,cost,tables,j,cache):
    ranks=sorted({0,max(0,j-1),j})
    flat=np.full_like(p,1./len(p))
    qs={'uniform':flat}
    for m in METHODS:
        for k in ranks:
            qs[m+str(k)]=tables[m][k]
    baseline=reduce(flat,p,h,tails(flat,p))
    rows={}
    for name,q in qs.items():
        if name not in cache:
            cache[name]=tails(q,p)
        rows[name]=summarize(p,q,h,cost,cache[name],baseline)
    for k,w in [('top1',.01),('top10',.10)]:
        assert all(z is None or abs(z-w)<1.e-9 for z in rows['uniform'][k])
    raw=int(h[1:].sum())
    assert abs(rows['uniform']['per_10k'][0]-raw*1.e4/cost.sum())<1.e-9
    assert np.bincount(task).sum()==h.shape[1]
    return rows


def run(root,n):
    assert n in STEPS
    task,_,p,_=inputs(root)
    flat=torch.full((SIZE,),1./SIZE,dtype=torch.float64)
    target=torch.from_numpy(p)
    law(target,flat,(target/flat).float())
    f,proof=audit(BASE,n)
    assert f['table']==TABLE
    sources={BASE:proof}
    roster=[]
    for m in METHODS:
        d,sources[m]=audit(m,n)
        table,stamps=donor(root,d,task,p)
        roster.append((m,d,table,stamps))
    tables={m:z.numpy() for m,_,z,_ in roster}
    hist={}
    for j,first,last in windows(n):
        hist[first,last]=dict(index=j,h=np.zeros((3,SIZE),dtype=np.int64),cost=np.zeros(SIZE,dtype=np.int64),ranks=[])
    common=[]
    for rank,seed in enumerate(SEEDS):
        u,_,_=tape(root,f,rank,flat[None],None)
        shared={}
        cuts={}
        for m,d,z,_ in roster:
            _,cuts[m],shared[m]=tape(root,d,rank,z,u)
        common.append(dict(seed=seed,checked=shared,offsets=cuts))
        del u
        r=inspect(root,f['stem'],'control',seed,f['ranks'][rank],p,flat.numpy(),32*n,True)
        assert len(np.unique(r['where']))==len(r['where'])
        r['duration']=lengths(r['at'],r['finish'],r['where'],WIDTH,n*32)
        assert (r['duration'][r['where'][r['safety']==0]]==350).all()
        for (first,last),item in hist.items():
            j=item['index']
            floor=max(v[j] for v in cuts.values())
            h,duration,counter=tally(r,first,last,floor,SIZE)
            item['h']+=h
            item['cost']+=duration
            item['ranks'].append(dict(seed=seed,**counter))
        del r
    records=[]
    cache={}
    for (first,last),item in hist.items():
        j=item['index']
        h=item['h']
        cost=item['cost']
        assert h[0].sum()>0
        result=metrics(task,p,h,cost,tables,j,cache)
        digest_h=sha256(h.astype('<i8').tobytes()+cost.astype('<i8').tobytes()).hexdigest()
        records.append(dict(first=first,last=last,index=j,through=last+350,counts=h.sum(1).tolist(),
                            steps=int(cost.sum()),ranks=item['ranks'],methods=result,tally=digest_h))
    return dict(budget=n,bank=BANK,control=BASE,sources=sources,checks=common,stamps={m:s for m,_,_,s in roster},
                fields=['failure','safety','timeout'],per_10k=['failure','safety','timeout','ess'],windows=records)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

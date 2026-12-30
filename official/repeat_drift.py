"""Check frozen 72k proposals at 80k using complete unsplit reference trajectories."""
import sys,json,io
from pathlib import Path
import numpy as np
import torch
from repeat_fit import source,check
from repeat_score import FIT,check_laws
from repeat_law import fingerprint,law
from repeat_stats import COLS,REPS
from slot_limit_read import load,bank,reduce_data,HASHES

EIGHT='1e696ac71b0a8587fe6661ce2a1a9c1fd0671cd4d0ea29352aad9fdba9ae3242'
NAMES=('actual','current','R','X','T','G','slot','uniform')
PAIRS=tuple((s,'actual') for s in NAMES[1:])+(('X','current'),('X','R'),('G','X'),('G','T'),('X','slot'))
SEED=114721


def read(work,root,jobs):
    p,q,_=source(work)
    policies=check_laws(work,p,q)
    src=json.loads(load(work/'drift76formal.json',EIGHT))
    assert src['count']==288 and src['horizon']==768 and src['window']==[352,416]
    assert src['policy'].startswith('b5373acce6d') and src['table'].startswith('06faf427')
    assert len(src['records'])==576 and len(src['measure'])==288
    risk=root/'target20/search/SearchGrowplainS76U4000/risk-128000.pt'
    frozen=torch.load(io.BytesIO(load(risk,src['risk'])),map_location='cpu',weights_only=True)
    r=frozen['scores']
    assert frozen['summary']['at']==128000 and r.dtype==torch.float64 and (r>=0).all() and r.shape==p.shape
    d=law((.5/len(r)+.5*r/r.sum()).numpy())
    w=(p/d).astype(np.float32)
    policies['actual']=d
    assert all(np.max(np.abs(u*(p/u)-p))<1.e-18 for u in policies.values())
    seen={k:set() for k in ('rng','initial','file')}
    for f,h in HASHES.items():
        old=json.loads(load(work/f,h))
        for k,items in seen.items():
            items.update(a[k] for a in old['records'])
    parts=[]
    for h,name in enumerate(('First','Second','Third')):
        folder=jobs/('FzJudge'+name+'fz31')
        load(folder/'freeze.sha',src['version'])
        path=folder/'data/target20/search/SearchGrowplainS78U36'
        for j in range(96*h,96*(h+1)):
            for rank in (0,1):
                rec=src['records'][j*2+rank]
                for k,keys in seen.items():
                    assert rec[k] not in keys
                    keys.add(rec[k])
                s,c,v=bank(path,19100+j,rank,rec,src['center']['sha'],w,256)
                parts.append((s,c,v,np.full(len(s),j,np.int64)))
    data=tuple(map(np.concatenate,zip(*parts,strict=True)))
    x=np.asarray(src['measure'])[:,:4]
    stats=reduce_data(*data,x)
    assert int(stats[:,0].sum())==src['detail']['reference']==162140
    return p,policies,data,src


def rows(data,tables):
    i,t,v,b=data
    origin=tables['actual'][i]
    out=[np.bincount(b)]
    for k in NAMES:
        r=tables[k][i]/origin
        for value in [t*r,v[:,0]/r,v[:,1]/r]:
            out.append(np.bincount(b,weights=value))
    return np.stack(out,axis=1)


def costs(z):
    z=np.atleast_2d(z)
    assert z.shape[1]==1+3*len(NAMES) and np.isfinite(z).all()
    a=(z[:,1:]/z[:,:1]).reshape(len(z),len(NAMES),3)
    assert a.min()>0.
    v=np.concatenate([a[:,:,1:],a[:,:,1:]*a[:,:,:1]],axis=2)
    diff=np.stack([v[:,NAMES.index(l)]/v[:,NAMES.index(r)]-1 for l,r in PAIRS],1)
    return a,diff


def analyze(x):
    assert x.shape==(288,25)
    base,y=costs(x.sum(0))
    rng=np.random.default_rng(SEED)
    draws=sum(rng.multinomial(96,np.full(96,1/96),size=REPS)@a for a in np.split(x,3))
    _,u=costs(draws)
    assert u.shape==(REPS,12,4)
    se=u.std(0,ddof=1)
    assert se.min()>1.e-13
    q=float(np.quantile((abs(u-y)/se).max((1,2)),.95))
    stats={a+'_'+b:{col:dict(mean=t,se=s,ci=[t-q*s,t+q*s]) for col,t,s in zip(COLS,r,v,strict=True)}
           for (a,b),r,v in zip(PAIRS,y[0],se,strict=True)}
    ok=all(stats[k]['raw']['ci'][1]<0. and stats[k]['adam']['ci'][0]<=0. for k in ('X_actual','X_current'))
    return dict(arms=NAMES,seed=SEED,reps=REPS,family=48,critical=q,passed=bool(ok),
                estimates=stats,means=base[0].tolist(),sums=x.tolist())


if __name__=='__main__':
    assert len(sys.argv)==5
    torch.set_num_threads(1)
    work,root,jobs,dest=map(Path,sys.argv[1:])
    p,laws,items,src=read(work,root,jobs)
    d=analyze(rows(items,laws))
    d.update(target=fingerprint(p),actual=fingerprint(laws['actual']),fit=FIT,source=EIGHT,
             trials=len(items[0]),policy=src['policy'],risk=src['risk'])
    with dest.open('x') as f:
        json.dump(d,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(check(dest),d['critical'],d['passed'])
    for k,z in d['estimates'].items():
        print(k,np.round(100*np.array([v['mean'] for v in z.values()]),3),np.round(100*np.array(z['raw']['ci']),3))

"""Paired transfer diagnostics. Use a common live set for both copies of every source."""
import json
from pathlib import Path

import numpy as np
import torch

from five_banks import OFFICIAL
from fixed_five import TASKS
from state_risk import digest,load

WARM=(12,24,32,40,48,56,64,72)
DIRECTIONS=((1,3),(3,1))


def quantiles(values):
    assert values.ndim==1 and len(values) and np.isfinite(values).all()
    return dict(n=len(values),mean=float(values.mean()),median=float(np.median(values)),
                p95=float(np.quantile(values,.95)),p99=float(np.quantile(values,.99)),maximum=float(values.max()))


def live_sets(data):
    assert data.ndim==3 and data.shape[0]==8 and data.shape[2]==15
    assert np.isfinite(data).all() and data.min()>=0
    done=data[:,:,[3,5,10]]
    bits=data[:,:,[4,6,11]]
    assert np.isin(done,[0,1]).all() and np.isin(data[:,:,:2],[0,1]).all()
    assert np.array_equal(bits.astype(int),bits) and bits.max()<32
    assert np.array_equal(done,bits!=0)
    after=(~done.any(2)).astype(int).cumprod(axis=0).astype(bool)
    before=np.vstack((np.ones((1,data.shape[1]),dtype=bool),after[:-1]))
    assert np.array_equal(after,data[:,:,1]) and np.array_equal(before,data[:,:,0])
    return before,after


def record(row,j):
    source,dest=DIRECTIONS[j//8]
    assert (row['rep'],row['source'],row['other'],row['warm'])==(j,source,dest,WARM[j%8])
    x=row['base'].numpy()
    states=row['data'].numpy()
    n=len(x)
    assert x.shape==(n,9) and 64<=n<=320 and states.shape==(8,n,15)
    assert np.isfinite(x).all() and x.min()>=0
    assert len(set(x[:,:3].ravel()))==3*n and x[:,:3].max()<4096
    assert np.array_equal(x[:,:3],x[:,:3].astype(int))
    assert (x[:,4]>3).all() and x[:,4].max()<=row['warm']
    assert x[:,5:7].min()>0 and x[:,7:].max()<=2.e-5
    live_sets(states)
    text=f'REPLAY {j} {n} {int((x[:,3]>0).sum())} {int(states[-1,:,1].sum())} {float(x[:,7:].max())}'
    return text,(x,states)


def trial(name,seed):
    path=Path(name+'.pt')
    log=Path(name+'.log')
    proof=load(path)
    assert (proof['seed'],proof['model'],len(proof['records']))==(seed,OFFICIAL,16)
    lines=log.read_text().splitlines()
    def entries(tag):
        return [x for x in lines if x.startswith(tag+' ')]
    assert entries('CAP')==['CAP 0.0'] and len(entries('FIVE_OFFICIAL'))==1
    entry,=entries('CONTINUE')
    assert digest(Path(entry.split()[1]))==OFFICIAL and entry.split()[2:4]==['next','54001']
    assert not any('SOLVER_FAULT' in s or s.startswith(('RuntimeError','Traceback','POOL_UPDATE ')) for s in lines)
    assert entries('END_TWINS')==['END_TWINS '+digest(path)]
    rows=[record(r,j) for j,r in enumerate(proof['records'])]
    assert entries('REPLAY')==[s for s,_ in rows]
    return [data for _,data in rows],dict(seed=seed,file=digest(path),log=digest(log))


def combine(rows):
    return np.vstack([x for x,_ in rows]),np.concatenate([v for _,v in rows],axis=1)


def measure(x,d,mask,step):
    before,after=live_sets(d)
    i=step-1
    present=mask&before[i]
    active=mask&after[i]
    def summary(index):
        fields=d[i]
        diff=fields[:,index+3]
        return dict(done_mismatch=int((present&(fields[:,3]!=fields[:,index])).sum()),
                    flag_mismatch=int((present&(fields[:,4]!=fields[:,index+1])).sum()),
                    policy=quantiles(diff[active]),perception=quantiles(fields[active,index+4]),
                    reward=quantiles(fields[present,index+2]),
                    above_01=int((diff[active]>.01).sum()),above_10=int((diff[active]>.10).sum()))
    a,b=(summary(k) for k in (5,10))
    left,right=d[i,active,8],d[i,active,13]
    z=right-left
    return dict(before=int(present.sum()),live=int(active.sum()),same=a,cross=b,
                difference=quantiles(z),larger=int((z>0).sum()),equal=int((z==0).sum()),
                smaller=int((z<0).sum()),ratio_of_means=float(right.mean()/left.mean()) if left.mean() else None)


def evaluate(rows):
    x,d=combine(rows)
    before,after=live_sets(d)
    assert len(rows)==16
    out=dict(n=len(x),any_force=int((x[:,3]>0).sum()),max_state_error=float(x[:,7:].max()),
             offset_same=quantiles(x[:,5]),offset_cross=quantiles(x[:,6]))
    for key,mask in [('all',np.ones(len(x),bool)),('positive_force',x[:,3]>0),('zero_force',x[:,3]==0)]:
        if (after[-1]&mask).any():
            out[key]={str(step):measure(x,d,mask,step) for step in (1,8)}
    for k,idx in [('same',5),('cross',10)]:
        flag=before&(d[:,:,4]!=d[:,:,idx+1])
        done=before&(d[:,:,3]!=d[:,:,idx])
        assert (flag.sum(0)<=1).all() and (done.sum(0)<=1).all()
        out[k+'_8step_mismatch']=dict(terminal=int(done.any(0).sum()),flags=int(flag.any(0).sum()))
        for limit in (1,8):
            mismatch=d[:limit][flag[:limit]]
            changes,counts=np.unique(mismatch[:,[4,idx+1]].astype(int),axis=0,return_counts=True)
            out[k+f'_through_{limit}']=[dict(source=int(a),copy=int(b),n=int(c))
                                       for (a,b),c in zip(changes,counts,strict=True)]
            assert sum(int(c) for c in counts)==int(flag[:limit].any(0).sum())
    per=[]
    for j,(base,states) in enumerate(rows):
        active=states[0,:,1].astype(bool)
        a,b=[states[0,active,k] for k in (8,13)]
        per.append(dict(seed=206+j//8,warm=WARM[j%8],live=int(active.sum()),
                        same=float(a.mean()),cross=float(b.mean()),difference=float((b-a).mean())))
    out['groups']=per
    out['groups_higher']=sum(int(d['difference']>0) for d in per)
    return out


def run():
    trials,files=zip(*(trial(f'twins63g{i}a',206+i) for i in range(2)),strict=True)
    directions={}
    for j,(source,dest) in enumerate(DIRECTIONS):
        rows=[v for group in trials for v in group[8*j:8*(j+1)]]
        directions[f'{source}_to_{dest}']=evaluate(rows)
    return dict(model=OFFICIAL,tasks=list(TASKS),files=files,directions=directions,
                bits=dict(success=1,time_out=2,abnormal=4,assembly_contact_force=8,oob=16,solver_fault=32))


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(),allow_nan=False,indent=2))

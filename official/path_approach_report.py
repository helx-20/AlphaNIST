"""On separate recorded rollouts compare difficulty among retained and other successes."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
import torch

from path_trajectory import one,digest,ARCHIVE,TASKS,ACTOR
from path_geometry import coordinates
from path_approach import trace
from probe_stats import intervals

ALT='StableX20-train'
STAMP='b537e01bf2f05eb32616830165ac3b100200953bcdc21e87af7659d5d16fc146'
METHODS=('union','original','approach','lost')
METRICS=('success','timeout','safety','contact','repeats','sum_other_failed',
         'warning','at_least_8_left','alerts_success','alerts_fail')


def features(x):
    slot,task,t,code,bits,entered,first,force,next_t=x.T
    assert len(np.unique(task))==1
    n=np.bincount(slot)
    alive=np.flatnonzero(n)
    failed=code>0
    f=np.bincount(slot,weights=failed)
    r=~failed&(n[slot]>1)
    p=np.divide(f[slot],n[slot]-1,out=np.zeros(len(slot)),where=r)
    data=[]
    for high,lead in [( (bits>0)|(next_t>=0), np.minimum(np.where(first>=0,first,t),np.where(next_t>=0,next_t,t)) ),
                      (bits>0,first),(next_t>=0,next_t),((bits&2)>0,None)]:
        # Time summaries refer to a pre-outcome trigger. The failure-only postlabel has no alert time.
        found=np.zeros(len(slot),bool) if lead is None else (lead>=0)&(lead<t)
        supplied=np.zeros(len(slot),bool) if lead is None else found&(t-lead>=8)
        a=np.stack((~failed,code==1,code==2,force,r,p,found,supplied,found&~failed,found&failed),1)
        z=np.zeros((len(n),2,len(METRICS)))
        np.add.at(z,(slot,high.astype(int)),a)
        data.append(z[alive])
    return np.stack(data,1)


def compare(x):
    a=x[...,5]/x[...,4]
    return a[...,1]-a[...,0]


def summarize(x):
    assert x.shape==(4,2,len(METRICS))
    ans={}
    for k,z in zip(METHODS,x,strict=True):
        out=[]
        for v in z:
            row={a:int(b) if j!=5 else float(b) for j,(a,b) in enumerate(zip(METRICS,v,strict=True))}
            row['rate']=float(v[5]/v[4]) if v[4] else None
            out.append(row)
        if k=='lost':
            for v in out:
                for key in METRICS[6:]:
                    del v[key]
        ans[k]=out
    return ans


def paired(x):
    tables=[features(x[x[:,1]==t]) for t in range(5)]
    rng=np.random.default_rng(8642)
    stats=[]
    draws=[]
    view={}
    for k,v in zip(TASKS,tables,strict=True):
        z=v.sum(0)
        view[k]=summarize(z)
        stats.append(compare(z))
        w=v[:,:,:,4:6].reshape(len(v),-1)
        cols=[]
        for _ in range(50):
            ids=rng.integers(len(v),size=(100,len(v)))
            copies=np.array([np.bincount(y,minlength=len(v)) for y in ids],dtype=float)
            block=(copies@w).reshape(100,4,2,2)
            assert (block[...,0]>0).all()
            rates=block[...,1]/block[...,0]
            cols.append(rates[:,:,1]-rates[:,:,0])
        draws.append(np.concatenate(cols))
    point=dict(zip(METHODS,np.mean(stats,0)*100.,strict=True))
    boot=dict(zip(METHODS,np.mean(draws,0).T*100.,strict=True))
    results=intervals(point,boot,METHODS)
    all_rows=np.concatenate(tables).sum(0)
    assert (all_rows[:,:,:3].sum((1,2))==len(x)).all()
    return dict(seed=8642,draws=5000,by_task=view,overall=summarize(all_rows),equal_task_pp=results)


def data(root,folder,stamp):
    p=root/'rollouts'/folder
    assert digest(p/'index.json')==stamp
    z=json.loads((p/'index.json').read_bytes())
    assert z['horizon_steps']==375 and digest(p/'bank.pt')==z['bank']
    cells=torch.load(p/'bank.pt',weights_only=True,map_location='cpu')['cells'].numpy()
    xx=[]
    missed=[]
    sources={}
    for r in z['trials']:
        path=p/f"batch-{r['seed']}.pt"
        sources[path.name]=digest(path)
        x,_=one(path,r,z['bank'],cells)
        obj=torch.load(path,weights_only=True,map_location='cpu')
        t=obj['policy'].numpy()
        offsets=obj['offsets'].numpy()
        hit=trace(t,offsets,x[:,1])
        force=np.asarray(r['outcome'],int)[:,1]
        xx.append(np.column_stack((x,force,hit)))
        for i in np.flatnonzero((x[:,3]>0)&(x[:,4]==0)):
            a,b=offsets[i:i+2]
            d,h,u=coordinates(t[a:b,28:35])
            k=np.argmin(np.hypot(d,h.clip(min=0)))
            flag=next(j for j,val in enumerate(r['outcome'][i]) if val)
            missed.append((flag,b-a,1.e3*d[k],u[k],h[k]*1.e3,hit[i]>=0))
    assert len(sources)==len(xx)==(16 if folder==ALT else 8)
    return dict(archive=stamp,bank=z['bank'],inputs=sources),np.concatenate(xx),np.asarray(missed)


def breakdown(x):
    assert len(x)==529
    row={}
    for i,k in zip([0,1,2,4],['abnormal','force','oob','timeout'],strict=True):
        y=x[x[:,0]==i]
        row[k]=dict(n=len(y),alarm=int(y[:,-1].sum()),
                    median=np.median(y[:,1:5],axis=0).tolist(),first_8=int((y[:,1]<=8).sum()))
    return row


def run(root):
    sources={}
    diff=[]
    for k,h in ARCHIVE.items():
        sources[k],_,d=data(root,k,h)
        diff.append(d)
    sources[ALT],x,_=data(root,ALT,STAMP)
    return dict(actor=ACTOR,sources=sources,old_missed=breakdown(np.concatenate(diff)),
                fresh=ALT,n=len(x),slots=len(np.unique(x[:,0])),arms=METHODS,
                metrics=METRICS,**paired(x))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))

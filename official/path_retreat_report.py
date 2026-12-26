"""Fresh check of two retreat definitions and entrance conventions."""
import sys
import json
from pathlib import Path
import numpy as np
import torch
from path_retreat import trajectory,DEPTH
from path_trajectory import TASKS,ACTOR,one,digest
from path_approach_report import ALT,STAMP
from path_approach import trace
from probe_stats import intervals

NEW='StableX19-train'
PIN='e10eef848c82b88dd3ef9ad49faf07d929ef22bda688f74c3bfd38cf2689244c'
LABELS=('full','five')
SETS=('outside','positive_z')
FIELDS=('success','timeout','safety','repeat_success','other_failure_sum','success_lead8','failure_lead8')


def read(root,name,stamp):
    folder=root/'rollouts'/name
    assert digest(folder/'index.json')==stamp
    z=json.loads((folder/'index.json').read_bytes())
    assert z['horizon_steps']==375 and z['bank']==digest(folder/'bank.pt')
    cells=torch.load(folder/'bank.pt',weights_only=True,map_location='cpu')['cells'].numpy()
    files={}
    raw=[]
    for row in z['trials']:
        f=folder/f"batch-{row['seed']}.pt"
        files[f.name]=digest(f)
        x,_=one(f,row,z['bank'],cells)
        data=torch.load(f,weights_only=True,map_location='cpu')
        args=(data['policy'].numpy(),data['offsets'].numpy(),x[:,1])
        stage,positive,aligned,height,a,b=trajectory(*args)
        old=trace(*args)
        raw.append(np.column_stack([x[:,:4],stage,positive,aligned,a,b,old,height]))
    assert len(files)==len(raw)==16
    return dict(index=stamp,inputs=files,bank=z['bank']),np.concatenate(raw)


def old_test(x):
    unmarked=x[(x[:,9]<0)&(x[:,3]==0)]
    extra=unmarked[unmarked[:,4]==2]
    diff=(-extra[:,10]-DEPTH[extra[:,1].astype(int)])*1000.
    assert len(unmarked)==7824 and len(extra)==25
    assert (unmarked[:,6]==1).all() and (extra[:,1]==0).all() and (diff>0).all()
    return dict(total=len(unmarked),outside=len(extra),deeper_gear_mm=[float(diff.min()),float(diff.max())],
                positive=int(unmarked[:,5].sum()),aligned=int(unmarked[:,6].sum()))


def contributions(x):
    slot,task,t,code,st,pos,ali,full,five,old=x[:,:10].astype(int).T
    assert len(np.unique(task))==1
    n=np.bincount(slot)
    ids=np.flatnonzero(n)
    ok=code==0
    f=np.bincount(slot,weights=~ok)
    avail=ok&(n[slot]>1)
    rate=np.divide(f[slot],n[slot]-1,out=np.zeros(len(slot)),where=avail)
    # The anchor is in the subset. Other occurrences of its slot use the complete sample.
    groups=np.stack([st==2,pos>0,st==0,st==1],1)
    assert np.all((pos==0)|(st==2))
    out=np.zeros((len(n),4,2,2,len(FIELDS)))
    for k,alarm in enumerate((full,five)):
        hit=alarm>=0
        early=hit&(t-alarm>=8)
        v=np.stack([ok,code==1,code==2,avail,rate,ok&early,(~ok)&early],1)
        for i,g in enumerate(groups.T):
            np.add.at(out[:,i,k],(slot[g],hit[g].astype(int)),v[g])
    return out[ids]


def diff(z):
    assert (z[...,3]>0).all()
    r=z[...,4]/z[...,3]
    return r[...,1]-r[...,0]


def reduce_task(data):
    out=[]
    for label,cols in zip((*SETS,'aligned','inside_off_axis'),np.moveaxis(data,1,0),strict=True):
        item={}
        for rule,s in zip(LABELS,np.moveaxis(cols,1,0),strict=True):
            a=s[:,:,0]
            multi=a.sum(1)>=2
            both=(a>0).all(1)
            z=s.sum(0)
            item[rule]=dict(repeated=int(multi.sum()),mixed=int(both.sum()),
                            counts=z.tolist())
        out.append((label,item))
    return dict(out)


def summarize(rows):
    x=[]
    draws=[]
    tables=[]
    rng=np.random.default_rng(8643)
    by_task={}
    for i,k in enumerate(TASKS):
        a=contributions(rows[rows[:,1]==i])
        tables.append(a)
        by_task[k]=reduce_task(a)
        z=a[:,:2]
        x.append(diff(z.sum(0)))
        # Only slot totals from the two registered anchor subsets enter these intervals.
        h=z[...,3:5].reshape(len(z),-1)
        rep=[]
        for _ in range(50):
            ids=rng.integers(len(z),size=(100,len(z)))
            w=np.asarray([np.bincount(r,minlength=len(z)) for r in ids],float)
            m=(w@h).reshape(100,2,2,2,2)
            assert (m[...,0]>0).all()
            q=m[...,1]/m[...,0]
            rep.append(q[:,:,:,1]-q[:,:,:,0])
        draws.append(np.concatenate(rep))
    names=[a+'_'+k for a in SETS for k in LABELS]
    data=np.concatenate(tables)
    total=data.sum(0)[:,:,:,:3].sum((2,3))
    assert (total[[0,2,3]].sum(0)==len(rows)).all()
    est=dict(zip(names,np.mean(x,0).reshape(-1)*100.,strict=True))
    vals=dict(zip(names,np.mean(draws,0).reshape(5000,4).T*100.,strict=True))
    return dict(groups=reduce_task(data),by_task=by_task,seed=8643,draws=5000,
                registered=intervals(est,vals,names[:2]),expanded=intervals(est,vals,names))


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    source,old=read(root,ALT,STAMP)
    checked=old_test(old)
    inputs,rows=read(root,NEW,PIN)
    assert source['bank']!=inputs['bank']
    print(json.dumps(dict(actor=ACTOR,old=source,prior=checked,new=inputs,fields=FIELDS,n=len(rows),
                          **summarize(rows)),indent=1,allow_nan=False))

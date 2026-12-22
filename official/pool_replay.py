"""Replay the low-score lottery on untouched natural trajectories at 8-step intervals."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from advantage_check import sha_file
from drift_plan import CLOCK, ROUNDS, WARM, HORIZON, TICKS, LANES
from five import TASKS
from state_risk import digest, load, predict
from timing_diagnostic import models
from timing_report import link

SEED = 815793
LABELS = ('success','safety','timeout')


def assignment(task,age,root,c,t,coins,protect,retire):
    """Only ex ante information. No generated paths. Optionally track lane eligibility."""
    nchecks,nlanes=task.shape
    assert age.shape==root.shape==c.shape==t.shape==task.shape
    assert np.isfinite([c,t]).all() and min(c.min(),t.min())>=0 and max(c.max(),t.max())<=1
    mass=np.full(int(root.max())+1,4,dtype=np.int8)
    pool=np.zeros_like(age,bool)
    drawn=pool.copy()
    fan=np.zeros_like(age)
    for i in range(nchecks):
        assert len(np.unique(root[i]))==nlanes
        units=mass[root[i]]
        for k in range(5):
            ids=np.flatnonzero((task[i]==k)&(age[i]>0)&(units>=2))
            n=len(ids)
            order=ids[np.argsort(-c[i,ids],kind='stable')]
            low=order[n//50:][::-1]
            low=low[units[low]==4]
            if protect:
                low=low[np.argsort(c[i,low].astype(float)+t[i,low],kind='stable')]
            cap=len(low)//4
            src=order[:min(n//50,cap)]
            four=(np.arange(len(src))<n//200)&(units[src]==4)
            mult=np.where(four&(four.cumsum()<=(cap-len(src))//2),4,2)
            size=int((mult-1).sum())
            group=low[:4*size].reshape(size,4)
            lost=group[np.arange(size),coins[i,k,:size]]
            fan[i,src]=mult
            pool[i,group]=True
            drawn[i,lost]=True
            if retire:
                # All four become ineligible (including survivors). No clones are simulated.
                mass[root[i,group]]=0
                mass[root[i,src]]//=mult.astype(np.int8)
    assert not (pool&(fan>0)).any() and not (drawn&~pool).any()
    assert not (pool&(age==0)).any() and not ((fan>0)&(age==0)).any()
    assert 4*drawn.sum()==pool.sum() and drawn.sum()==(fan-(fan>0)).sum()
    if retire:
        assert len(np.unique(root[pool]))==pool.sum()
    return fan,pool,drawn


def counts(tasks,labels,weights=None):
    a=np.bincount(3*tasks+labels,weights=weights,minlength=15).reshape(5,3)
    return dict(total=a.sum(0).tolist(),by_task=a.tolist())


def summarize(root,task,label,pool,drawn):
    """One coin per disjoint quartet. Repeat exposures use independent coins."""
    ids,idx,n=np.unique(root[pool],return_index=True,return_counts=True)
    tp=task[pool]
    lp=label[pool]
    _,ix=np.unique(root[drawn],return_index=True)
    return dict(pool=counts(tp,lp),pool_starts=counts(tp[idx],lp[idx]),
                drawn=counts(task[drawn],label[drawn]),
                drawn_starts=counts(task[drawn][ix],label[drawn][ix]),
                expected=counts(tp,lp,np.full(len(tp),.25)),
                expected_starts=counts(tp[idx],lp[idx],1.-np.power(.75,n)))


def run(root,it):
    report=json.loads(Path(__file__).with_name(f'timingFlow{it}.json').read_text())
    folder=root/'balanced20'/f'timing{it}'
    assert digest(folder/'stream.pt')==report['source']
    raw=load(folder/'stream.pt')
    assert raw['config']==report['settings'] and raw['signature']==report['initial']
    assert raw['features']==report['features']==sha_file(folder/'features.pt')
    assert list(TASKS)==report['tasks']
    x=torch.load(folder/'features.pt',map_location='cpu',weights_only=True,mmap=True)
    assert x.shape==(TICKS,LANES,294)
    ticks=WARM+np.arange(ROUNDS)*CLOCK
    tape=raw['tape'].numpy()
    cells=raw['cells'].numpy()
    link(tape,cells,raw['starts'],WARM,HORIZON)
    rid,slot,age,done,failed,safety=np.moveaxis(tape,-1,0)
    r=rid[ticks]
    task=cells[slot[ticks]]%5
    start=ticks[:,None]-age[ticks]
    cohort=(start>=WARM)&(start<=TICKS-HORIZON)
    # Check outcomes for all paths already live at the first inspection, too.
    d,l=np.where(done)
    ix=rid[d,l]
    assert len(ix)==len(np.unique(ix))
    classes=np.full(raw['starts'],-1)
    classes[ix]=2*failed[d,l]-safety[d,l]
    labels=classes[r]
    assert labels.min()>=0 and labels.max()<=2
    (net,_),_,_=models(root/'rollouts')
    p=torch.stack([predict(net,x[t]).softmax(1) for t in ticks]).numpy()
    c=raw['scores'].numpy()[ticks,:,0]
    err=float(np.abs(p[:,:,1]-c).max())
    assert p.shape==(*c.shape,3) and err<=.002
    coins=np.random.default_rng(SEED).integers(0,4,(len(ticks),5,LANES//4))
    out=dict(source=report['source'],features=raw['features'],settings=raw['config'],
             seed=SEED,labels=list(LABELS),tasks=list(TASKS),cpu_max_error=err,
             schedule=[int(ticks[0]),int(ticks[-1]),CLOCK],quota=50)
    for scheme,retire in [('unit',False),('retire',True)]:
        results={}
        for rule,protect in [('safety',False),('total',True)]:
            f,g,z=assignment(task,age[ticks],r,c,p[:,:,2],coins,protect,retire)
            results[rule]=dict(all=summarize(r,task,labels,g,z),
                               cohort=summarize(r,task,labels,g&cohort,z&cohort),
                               sources=int((f>0).sum()),four=int((f==4).sum()))
            if not protect:
                f0,g0,z0=f,g,z
        if not retire:
            assert np.array_equal(f0,f)
        results['shared']=dict(sources=int(((f0>0)&(f>0)).sum()),pool=int((g0&g).sum()),
                               drawn=int((z0&z).sum()))
        out[scheme]=results
    return out


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps({str(it):run(Path(sys.argv[1]),it) for it in (53000,54000)},
                     indent=2,allow_nan=False))

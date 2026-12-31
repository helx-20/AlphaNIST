"""Exhaust the three outcome transitions, reject wrong labels and replay the bootstrap."""
import torch, numpy as np,json
from pathlib import Path
from copy import deepcopy
import mean_panel as a
from mean_entry import use_mean


def reject(f,*args):
    try:f(*args)
    except (AssertionError,KeyError):return
    raise AssertionError('unexpected acceptance')


def test():
    for i in range(3):
        for j in range(3):
            c=a.transfer(np.full(7,i),np.full(7,j))
            assert c[i,j]==7 and c.sum()==7
    reject(a.transfer,np.array([0]),np.array([3]))
    q='mza92'
    log=['EVAL_DONE 2560 ok']*8+[f"MEAN_ACTIONS {q} 1 3000 {a.PLANS['mean_entry.py']}"]
    a.event(log,q)
    reject(a.event,log+log[-1:],q)
    reject(a.event,log[1:],q)
    reject(a.event,log,'mzw85')
    reject(a.event,log[:-1]+[log[-1].replace('3000','2999')],q)
    m=type('Policy',(),{'output_mean':torch.zeros(4,8)})()
    assert use_mean(m,(),{'stochastic_output':True},torch.ones(4,8)).sum()==0
    reject(use_mean,m,(),{},torch.ones(4,8))
    rng=np.random.default_rng(81)
    x=rng.integers(-1,2,(5,5,4096,8))
    s=np.tile(np.arange(4096)%1739,(5,5,1))
    rep=a.analysis(x,s,100)
    assert rep['family']==8
    b=a.draw_by_task(x,s,100)
    r=np.random.default_rng(122031)
    ref=np.zeros_like(b)
    for g in range(5):
        for k in range(5):
            y=x[g,k]
            key=s[g,k]
            counts=np.bincount(key)
            means=np.stack([np.bincount(key,weights=p) for p in y.T],axis=1)
            for j in range(100):
                idx=r.integers(0,len(counts),len(counts))
                ref[k,j]+=np.sum(means[idx],axis=0)/counts[idx].sum()
    assert np.allclose(ref*20,b,atol=1.e-12)
    for i,t in enumerate(a.STAGES):
        row=rep['items'][t]
        assert abs(row['pp']-x[...,i].mean()*100)<1.e-11
        assert abs(row['se']-np.std(b.mean(0)[:,i],ddof=1))<1.e-11
    for t in a.STAGES[:5]:
        files={}
        d=a.bound(a.source.metadata(a.source.key(t)),files)
        o=a.bound(a.baseline(t),files)
        a.verify(o)
        train=o['training'][a.source.label(t)]
        a.confirm(t,d,train)
        for prop,wrong in [('multiplier',.6),('source',''),('mean_only',False),('gpu',[1]*5),('name','native')]:
            m=deepcopy(d)
            m['models'][a.source.key(t)][prop]=wrong
            reject(a.confirm,t,m,train)
    print('mean_action, 9 transitions, 25 invalid copies, paired slot replay, 5 native panels OK')


if __name__=='__main__':test()

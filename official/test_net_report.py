"""Check simultaneous family separation and reconstruction of partially used quotas."""
import numpy as np
import torch
from net_analysis import paired,delta,NAMES,PRIMARY
from net_report import RULES
from factor_report import reconstruct,desc
from cycle_rule import length_fit,lengths,FULL,REF,MAX


def check():
    x=np.array([10.,50.,6.,1.,2.,1.,3.,8.,8.,30.,12.,19.])
    base,v=delta(x)
    a=(x[0]+x[2:7])*(x[1]-x[7:])-base
    assert base==500 and np.array_equal(v[:5],a)
    assert v[5]+v[9]==v[6] and v[7]+v[9]==v[8]
    assert v[10]==a[2]-a[4] and v[11]==a[2]-a[0]
    rng=np.random.default_rng(121)
    raw=x+rng.random((4,16,12))
    r=paired(raw,400)
    assert r['defined'] and r['decision'] is True and r['all_decision'] is True
    primary=[]
    for k,age in r['comparisons'].items():
        assert set(age)==set(NAMES)
        for s,j in age.items():
            f=j['family']
            if f=='primary':
                primary.append((k,s))
            assert j['joint'][0]<=j[f][0]<=j['net']<=j[f][1]<=j['joint'][1]
    assert primary==[('all',s) for s in PRIMARY]
    assert paired(np.broadcast_to(x,(4,16,12)),300)['decision'] is None
    raw[...,1]=-10
    assert not paired(raw,200)['defined']
    gen=torch.Generator(device='cpu').manual_seed(70001)
    p=torch.rand(FULL,generator=gen)
    order=torch.randperm(FULL,generator=gen)
    table=length_fit(p,p,torch.ones_like(p))
    grid=torch.zeros((FULL,4),dtype=torch.double)
    grid[order[2*REF+11:2*REF+20],0]=1.
    grid[order[2*REF+23:2*REF+38],1]=2.
    grid[:,2]=-4.
    grid[:,3]=3.
    panel=dict(y=torch.ones(FULL,2),p=p,v=p,origin=p,x=torch.zeros(FULL,294),
               active=p>=0,order=order,grid=grid,score=grid[:,-1],estimate=lengths(table,p,p))
    n,ids,out,use=reconstruct(panel,{32:table},32,lambda a,b:grid,True)
    assert n==3840 and use.sum(0).tolist()==[24,9,15,0,24]
    assert not set(ids)&set(out) and len(ids)==38 and MAX==24
    v=np.zeros((len(ids),12))
    v[:,1:4]=1.
    v[:,-1]=15
    q=desc([(v,use,n)],RULES)['groups']
    assert q['raw']['n']==9 and q['calibrated']['thin']==15
    assert q['cal_ratio']['n']==0 and q['cal_ratio']['per_step'] is None
    print('primary two, secondary 58, common 60, partial quotas and empty lists passed')


if __name__=='__main__':
    torch.set_num_threads(2)
    check()

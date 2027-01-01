"""Independently enumerate labels and check both orders and paired cluster draws."""
from itertools import product
import numpy as np
from native_cross import CASES,P,Q,STD,mix,torch
from native_cross_panel import estimate,detail,project,SEED


def factors(v):
    b,e,a,z,c,y=v
    def pair(j,k):
        return [j-b,e-k,(j-b+e-k)/2,(e-j+k-b)/2,(b+e)-(j+k)]
    return [e-b,*pair(a,z),*pair(c,y),(a-z-c+y)/2]


def check():
    base={t:{STD:torch.arange(8).float()+1+i*10,'other':torch.tensor([i])}
          for i,t in enumerate((P,Q))}
    for name in CASES:
        src=P if 'old' in name else Q
        other=P if src==Q else Q
        x=mix(base,name)
        assert x['other'].item()==base[src]['other'].item()
        for j,val in enumerate(x[STD]):
            assert val==base[other if j==3 or 'all' in name else src][STD][j]
        x[STD][0]=-1
        assert (base[src][STD]>0).all() and (base[other][STD]>0).all()
    m=list(product(range(4),repeat=6))
    assert np.array_equal(project(m),np.array([factors(x) for x in m]))
    r=np.random.default_rng(244)
    a=r.integers(4,size=(5,5,4096,6))
    d=detail(a)
    for i,row in enumerate(d['by_task']):
        for k in range(4):
            assert list(np.array(row)[:,k])==factors((a[:,i]==k).sum((0,1)))
    slots=np.tile([0,0,1,2,3,3,3],(5,5,1))
    y=a[:,:,:7]
    result=estimate(y,slots,300)
    rng=np.random.default_rng(SEED)
    sims=np.zeros((300,12))
    for i in range(5):
        for j in range(5):
            for b in range(300):
                ids=rng.integers(0,4,4)
                part=np.concatenate([y[i,j,slots[i,j]==k] for k in ids])
                sims[b]+=np.asarray(factors((part==0).mean(0)))*4
    mu=np.array(factors((y==0).mean((0,1,2))))*100
    sd=sims.std(axis=0,ddof=1)
    c=np.quantile(np.max(np.abs((sims-mu)/sd),1),.95)
    assert abs(c-result['critical'])<1.e-9
    for k,z in enumerate(result['items'].values()):
        assert np.allclose(z['joint'],mu[k]+np.array([-1,1])*sd[k]*c)
    print('4 donors, 4096 code vectors, 5 tasks, 12 joint contrasts and 300 direct slot draws verified')


if __name__=='__main__':
    check()

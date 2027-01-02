"""Independently enumerate labels and check both orders and paired cluster draws."""
from itertools import product
import numpy as np
from native_cross import CASES,P,Q,STD,mix,torch
from native_cross_panel import estimate,detail,project,SEED,ORDER


def factors(v):
    b,e,a,z,c,y=v
    def pair(j,k):
        return [j-b,e-k,(j-b+e-k)/2,(e-j+k-b)/2,(b+e)-(j+k)]
    return [e-b,*pair(a,z),*pair(c,y),(a-z-c+y)/2]


def check():
    # Exercise the actual mapping from file names to contrasts independently of dict order.
    assert (P,Q)==('quietfive113','nativegdnah114')
    ids={'quietfive113':102138,'nativegdnah114':102034,'crossoldall114':102146,
         'crossoldfour114':102124,'crossnewall114':102004,'crossnewfour114':102031}
    assert set(ORDER)==set(ids) and len(ORDER)==len(ids)
    assert list(project([ids[k] for k in ORDER]))==[-104,8,30,19,-123,22,-14,3,-5.5,-98.5,17,24.5]
    for i,k in enumerate(ORDER[2:]):
        assert CASES[k]==((P,Q) if i%2==0 else (Q,P))+((tuple(range(8)) if i<2 else (3,)),)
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

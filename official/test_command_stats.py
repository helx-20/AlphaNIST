"""Synthetic ragged histories and explicit paired ratio covariance."""
import numpy as np
import torch
from command_path import schedule,select
from command_stats import outcomes,analyze

def run():
    torch.set_num_threads(2)
    raw=torch.tensor([1,2,1,4,3])
    cmd=torch.arange(11*15).reshape(11,15).float()
    tape,ok=schedule({'length':raw,'aux':cmd},4,'cpu')
    active=torch.ones(len(raw),dtype=torch.bool)
    live=torch.full((len(raw),8),-1.)
    for j in range(4):
        v=select(torch,live,tape[j],ok[j],active,True)
        assert torch.equal(select(torch,live,tape[j],ok[j],active,False),live)
        for i,n in enumerate(raw):
            assert torch.equal(v[i],cmd[raw[:i].sum()+j,7:] if j<n and active[i] else live[i])
        active[j]=False
    src=np.array([1,5,33,10,32,9,375,375])
    n=np.array([1,3,33,2,32,12,375,374])
    r=np.array([1,2,2,3,0,0,4,2])
    assert outcomes(src,(n,r)).tolist()==[1,0,1,3,2,4,3,0]
    z=np.random.default_rng(2341)
    n=6000
    t=z.integers(1,50,(n,2))
    f=z.random((n,2))<.23
    arr={'a':(t,np.where(f,2,0))}
    for x in 'co':
        arr[x]=(np.clip(t+z.integers(-1,2,(n,2)),1,375),z.integers(0,5,(n,2)))
    u=np.arange(n)//3
    b=u%25
    d=analyze(arr,u,b,256)
    assert d['meta']['units']==2000 and d['family']==15
    ck=[]
    for x in 'co':
        a,c=arr[x]
        ck.append((f&(a==t)&np.isin(c,[1,2])).sum(1))
    g=ck[1]-ck[0]
    p=g.sum()/f.sum()
    v=100*(g-p*f.sum(1))/f.sum()
    e=np.zeros(n//3)
    for i in range(25):
        h=b==i
        np.add.at(e,u[h],v[h]-v[h].mean())
    stat=d['items']['all_exact_delta']
    np.testing.assert_allclose([p*100,np.linalg.norm(e)],[stat['point'],stat['se']],rtol=1.e-11)
    arr['o']=arr['c']
    d=analyze(arr,u,b,256)
    assert all(m['interval'] is None and m['point']==0 for k,m in d['items'].items() if k.endswith('_delta'))
    print('command stream, terminal censoring, 15 ratios, common-slot standard error, identical arms OK')


if __name__=='__main__':
    run()

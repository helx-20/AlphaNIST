"""Test independence of permutation streams and recompute all leave-one statistics directly."""
from itertools import product
import numpy as np
import torch
from balance_update import moments,serial,schedule,perm_seed
from balance_update_stats import measures,simultaneous


def seeds():
    used=set()
    for part in ('pilot','formal'):
        for idx,j,r,b in product(schedule(part),range(4),range(2),range(2)):
            z=perm_seed(serial(idx,j),r,b)
            assert z not in used and z<97000000
            used.add(z)
    assert len(used)==98*16


def brute(x):
    m=x.mean(3)
    p=m.mean(2)
    n=len(x)
    norm=lambda y:(y*y).sum(-1)
    t=norm(p-p.mean(0)).sum(0)/(n-1)
    o=norm(x[:,:,:,0]-x[:,:,:,1]).mean((0,2))/2
    g=norm(m-p[:,:,None]).mean((0,2))-3*o/8
    t=t-o/8
    v=norm(x).mean((0,2,3))-np.mean([(p[i]*p[j]).sum(-1) for i in range(n) for j in range(n) if i!=j],0)
    np.testing.assert_allclose(t+g+o,v,atol=1e-12)
    out={}
    for k in (0,1):
        a=p[:,2]-p[:,k]
        b=np.mean([a[i]@a[j] for i in range(n) for j in range(n) if i!=j])
        stub='B'+'CR'[k]+'_'
        for name,y in [('pool',t),('group',g),('permutation',o),('variance',v)]:
            out[stub+name]=100*(y[2]-y[k])/v[k]
        out[stub+'bias2']=100*b/v[k]
        out[stub+'mse']=100*(v[2]-v[k]+b)/v[k]
    out['RC_variance']=100*(v[1]/v[0]-1)
    return out


def verify(n=13):
    rng=np.random.default_rng(112355)
    x=rng.standard_normal((n,3,4,2,7))
    x+=rng.standard_normal((n,3,4,1,7))
    x+=rng.standard_normal((n,3,1,1,7))
    x+=rng.standard_normal((1,3,1,1,7))
    u,d=zip(*(moments(torch.as_tensor(v)) for v in x))
    m=np.stack(u)
    a=m@m.transpose(0,2,1)
    b=m@m.sum(0).T-a
    args=[np.stack([v[k] for v in d]) for k in ('order','dispersion','second')]
    rows,pieces=measures(a,b,*args)
    assert len(rows)==13 and len(pieces)==4
    for j in range(n+1):
        ref=brute(x if j==0 else np.delete(x,j-1,axis=0))
        assert set(rows)==set(ref)
        for k,v in ref.items():
            np.testing.assert_allclose(rows[k][j],v,rtol=2e-12,atol=2e-11)
    res=simultaneous(rows,1000)
    assert len(res['rows'])==13 and res['critical']>1.5 and res['n']==n
    for y in args:
        y[0,1]+=.05
        try:measures(a,b,*args)
        except AssertionError:pass
        else:raise AssertionError('mismatch not detected')
        y[0,1]-=.05


if __name__=='__main__':
    seeds()
    verify()
    print('increment, group, order, pool and joint tests passed')

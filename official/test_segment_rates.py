"""Check aggregate allocation, multiple endings and variance normalization with an explicit matrix."""
import numpy as np
import torch
from segment_rates import row,split


def bad(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('invalid ledger accepted')


def case(n,seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(.7,1.6,(128,n))
    u=rng.uniform(.13,2.47,(128,n))
    # Cases include two kinds of failure terminal in one column and the last physical row.
    g=np.zeros((128,n),int)
    g[0,0]=1
    g[2,0]=2
    g[31,1]=1
    g[32,2]=2
    g[96,1]=1
    g[-1,-1]=2
    ix=np.flatnonzero(g)
    payload=(ix*2+g.ravel()[ix]-1).astype('int32')
    def pack(m):
        return m.reshape(4,32,n).transpose(0,2,1).reshape(4*n,32)
    a=pack(x)
    w=pack(u)
    c=pack(g)
    ids=rng.choice(4*n,size=n,replace=False)
    pick=np.zeros(4*n,dtype=bool)
    pick[ids]=True
    raw=np.column_stack((w.sum(1),a.sum(1),(a*a).sum(1),w.max(1)))
    groups=torch.zeros(2,2,5,dtype=torch.int64)
    for j,k in enumerate((pick,~pick)):
        groups[j,0,0]=(c[k]==0).sum().item()
        groups[j,1,0]=(c[k]>0).sum().item()
    z=dict(groups=groups,aux=torch.from_numpy(raw),ids=torch.from_numpy(ids),pi=torch.full((4*n,),.25,dtype=torch.float64),
           weight=w[pick].sum(),original=w[pick].sum(),avg=a.mean(),sd=a.std(ddof=1)+1.e-8,mass=w.mean(),
           lost=torch.from_numpy(payload))
    out,cols,events=row(z,'uniform',n)
    m=a.mean()
    d=a.std(ddof=1)+1.e-8
    seen=a[pick]
    std=seen.std(ddof=1)+1.e-8
    np.testing.assert_allclose(out['sd_multiplier'],d/std,rtol=1e-11)
    np.testing.assert_allclose(out['slope']*(seen-m)/d+out['shift'],
                               w.mean()/w[pick].mean()*(seen-seen.mean())/std,rtol=1e-10,atol=1e-12)
    cat=np.array([int(1 in t)+2*int(2 in t) for t in c])
    for k in range(4):
        mask=cat==k
        np.testing.assert_allclose(cols[:2,k],[mask.sum(),(mask&pick).sum()])
        np.testing.assert_allclose(cols[2,k],np.sum((a[mask]-m)**2)/np.sum((x-m)**2))
    np.testing.assert_allclose(events[0],[3,3])
    np.testing.assert_allclose(events[1],[(c[pick]==1).sum(),(c[pick]==2).sum()])
    np.testing.assert_allclose(events[2],events[0]/4)
    np.testing.assert_allclose(events[3],events[1])
    bad(lambda:split(dict(z,lost=z['lost'].roll(1)),n))
    bad(lambda:split(dict(z,lost=z['lost'][:-1]),n))
    bad(lambda:row(dict(z,avg=.0),'uniform',n))
    bad(lambda:row(dict(z,pi=z['pi']/2),'uniform',n))


if __name__=='__main__':
    for i in range(24):
        case([4,20,247][i%3],i)
    print('24 direct checks, 96 inconsistent records rejected')

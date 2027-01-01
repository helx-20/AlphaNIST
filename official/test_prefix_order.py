"""Check all assignment clocks, conditional finite population prices and full training dimensions."""
import torch
import numpy as np
from global_quota import CYCLE,profiles,quota,budget
from prefix_order import regular,bank,bins,layout,prices,metrics,bounds
from global_quota import layout as previous


def test():
    torch.set_num_threads(2)
    rng=torch.Generator().manual_seed(130518)
    x=torch.arange(20)
    a=bank(torch.device('cpu'))[1].long()
    # For any full stratum, the optimal fixed-size prefix coverage is within one appearance.
    for c,u in enumerate(a,1):
        assert u.sum(0).eq(c).all() and u.sum(1).eq(c).all()
        assert ((20*u.cumsum(1)-c*(x+1)).abs()<20).all()
        b=[9**(19-j)*10**j for j in range(20)]
        cost=lambda r:sum(sum(z*t for z,t in zip(row,b))**2 for row in r)
        newer=cost(u.tolist())
        older=cost([[int((t-j)%20<c) for t in CYCLE] for j in range(20)])
        assert newer<=older
        assert (newer<older)==(2<=c<=18)
    for d in (4,8):
        for n in [8,80,400,2592,8192]:
            w=torch.randn(n,generator=rng,dtype=torch.float64).exp().square()
            order=torch.randperm(n,generator=rng)
            c=quota(w,d)
            cnt=bins(c)[1:]
            energy=torch.zeros(21,dtype=torch.float64).scatter_add_(0,c,w)[1:]
            u=profiles(c.device)
            z=[]
            p=[]
            exposure=torch.zeros((20,n),dtype=torch.int64)
            for h in x:
                rows=layout(c,order,h,d)
                assert rows.shape==(20,n//d)
                assert (rows.sort(1).values.diff(dim=1)>0).all()
                exposure.scatter_add_(1,rows,torch.ones_like(rows))
                for rec,batch in [(z,rows),(p,previous(c,order,h,d))]:
                    incidence=torch.zeros(20,n,dtype=torch.float64).scatter_(1,batch,1.)
                    assert (incidence.sum(0)==c).all()
                    raw=(u@incidence)*(20/c.double())-u.sum(1,keepdim=True)
                    rec.append(raw)
            assert (exposure==c).all()
            mu,old,new=prices(cnt,c.device)
            for ref,actual in [(z,new),(p,old)]:
                array=torch.stack(ref)
                for j in range(20):
                    r=array[:,:,c==j+1]
                    if r.shape[-1]:
                        torch.testing.assert_close(mu[j],r.mean(2),atol=1e-13,rtol=1e-12)
                    if r.shape[-1]>1:
                        torch.testing.assert_close(actual[j],r.var(2),atol=2e-13,rtol=1e-12)
            ans=bounds(cnt,energy)/n**2
            torch.testing.assert_close(ans[0],budget(c,w),atol=1e-14,rtol=1e-11)
            assert (ans[1]<=ans[0]+1.e-13).all()
            torch.testing.assert_close(ans[0,0],ans[1,0])
        n=131072
        g=torch.randn(n//4,4,8,generator=rng,dtype=torch.float64)
        gram=g@g.transpose(1,2)
        c=quota(gram.diagonal(dim1=1,dim2=2).flatten(),d)
        x0=layout(c,torch.randperm(n,generator=rng),torch.tensor(9),d)
        assert x0.shape==(20,n//d) and (x0.sort(1).values.diff(dim=1)>0).all()
        v=metrics(gram,c,d)
        assert v.isfinite().all() and 0<=v[5]<1.e-20
    print('PASS: all prefix counts, 20 phases, conditional variance and 131072 rows')


if __name__=='__main__':
    test()

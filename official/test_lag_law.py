"""Probability mass in common versus overlap of fixed CDF intervals."""
import torch
from lag_law import overlap


def test():
    p=torch.tensor([.3,.2,.3,.2],dtype=torch.float64)
    q=torch.tensor([.2,.2,.3,.3],dtype=torch.float64)
    v=overlap(p,q)
    assert all(abs(v[k]-x)<1.e-10 for k,x in [('tv',.1),('overlap',.9),('cdf',.7)])
    assert v==overlap(q,p)
    assert abs(overlap(p,p)['cdf']-1)<1.e-12
    g=torch.Generator().manual_seed(5648)
    for _ in range(120):
        a,b=(torch.randint(1,10,(6,),generator=g) for _ in range(2))
        n,m=a.sum(),b.sum()
        x,y=torch.repeat_interleave(torch.arange(len(a)),m*a),torch.repeat_interleave(torch.arange(len(b)),n*b)
        r=overlap(a.double()/n,b.double()/m)
        assert abs(r['cdf']-float((x==y).double().mean()))<1.e-9


if __name__=='__main__':
    torch.set_num_threads(1)
    test()
    print('fixed CDF alignment checked')

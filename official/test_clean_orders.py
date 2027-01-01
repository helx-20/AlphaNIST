"""Independent enumeration of all quotas and twenty shifts, with dense signed Gram entries."""
import torch
from clean_orders import bank,labels,weights,select,realize


def verify():
    torch.set_num_threads(2)
    gen=torch.Generator().manual_seed(132002)
    n=torch.tensor(labels())
    g=torch.randn((len(n),4,7),dtype=torch.float64,generator=gen)
    q=g@g.mT
    lookup,menu,data=bank(q.device)
    plan,orig,chosen,ix=select(q,n)
    old=menu[0]
    expected=torch.tensor([0,10,5,15,2,12,7,17,4,14,9,19,1,11,6,16,3,13,8,18])
    assert torch.equal(old,expected)
    ref=torch.zeros((len(n),len(menu)),dtype=g.dtype)
    for shift in range(20):
        for j,row in enumerate(menu):
            ids=realize(n,row.expand(len(n),-1),torch.full((len(n),1),shift))
            hit=torch.zeros_like(n).scatter_add_(1,ids,torch.ones_like(ids))
            assert torch.equal(hit,n)
            x=g*(5/n.double())[:,:,None]
            draws=x[torch.arange(len(n))[:,None],ids]
            centered=draws-g.mean(1,keepdim=True)
            y=torch.zeros_like(centered[:,0])
            for t in range(20):
                y=.9*y+.1*centered[:,t]
            ref[:,j]+=y.square().sum(1)/20
    indices=lookup[(n[:,0]*18+n[:,1])*18+n[:,2]]
    torch.testing.assert_close(data[indices].bmm(q.flatten(1)[:,:,None]).squeeze(2),ref,
                               rtol=1.e-12,atol=1.e-14)
    torch.testing.assert_close(orig,ref[:,0])
    torch.testing.assert_close(chosen,ref.min(1).values)
    assert (chosen<=orig+1.e-14).all() and torch.equal(plan,menu[ix])
    assert (chosen<orig-1.e-8).any()
    print('ORDERS',len(n),len(menu),20,float(orig.sum()),float(chosen.sum()))


if __name__=='__main__':
    verify()

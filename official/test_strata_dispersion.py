"""Enumerate conditional class permutations, shuffled tiles and cyclic phases on small vector populations."""
import itertools
import numpy as np
import torch
from strata_dispersion import calculate
from strata_order import keys,sorted_order


def synthetic(K,f,cycle,rng):
    n=sum(f)
    counts=np.repeat(np.arange(1,K+1),f)
    assert counts.sum()%K==0
    s=np.arange(n)
    a=rng.normal(size=(n,4))
    a[:,1]=rng.integers(-1,2,size=n)
    profile=np.stack([np.eye(K)[0],np.ones(K)/K,np.arange(K)*.17,rng.normal(size=K)])
    def summary(groups):
        energy=np.zeros((2,2,K));gram=np.zeros((2,2,K,K))
        for j in range(2):
            vectors=[]
            for i,ids in enumerate(groups):
                p=ids if j==0 else tail[i]
                v=a[p]
                energy[j,:,i]=[np.square(v).sum(),np.square(v[:,1]).sum()]
                vectors.append(v.sum(0))
            x=np.stack(vectors)
            gram[j,0]=x@x.T
            gram[j,1]=x[:,1:2]@x[:,1:2].T
        return energy,gram
    f=np.asarray(f)
    bulk=[];tail=[];strata=[];groups=[]
    r=np.zeros((1,2,K))
    start=0
    for i,m in enumerate(f):
        u=s[start:start+m]
        start+=m
        b=u[:m//K*K];t=u[len(b):]
        bulk.append(b);tail.append(t)
        z=b[np.argsort(a[b,1],kind='stable')].reshape(-1,K)
        for part in z:
            p=a[part]
            h=p-p.mean(0)
            r[0,:,i]+=[np.square(h).sum(),np.square(h[:,1]).sum()]
        groups.extend([b,t]);strata.extend([*z,t])
    v,w=summary(bulk)
    pred,_=calculate(f,profile,cycle,v,w,r)
    ref=[]
    for bags in (groups,strata):
        order=np.array([list(itertools.chain.from_iterable(seq))
                       for seq in itertools.product(*(itertools.permutations(b) for b in bags))])
        assert np.array_equal(counts[order],np.broadcast_to(counts,order.shape))
        zz=order.repeat(counts,axis=1).reshape(len(order),-1,K)
        p=(a[zz]*K/counts[zz][...,None]).sum(1)/n
        diff=p-a.mean(0)
        assert np.max(np.abs(diff.mean((0,1))))<1.e-12
        val=np.stack([profile@diff[:,(np.asarray(cycle)+q)%K] for q in range(K)])
        ref.append(np.stack([np.square(val).sum(-1).mean((0,1)),np.square(val[...,1]).mean((0,1))],1))
    np.testing.assert_allclose(pred,ref,atol=2.e-12,rtol=2.e-12)
    assert np.all(pred[1,:,1]<=pred[0,:,1]+1.e-12)
    assert (pred[1]<=pred[0]*K/(K-1)+1.e-12).all()


def order_test():
    torch.set_num_threads(2)
    torch.manual_seed(97249)
    for n in [18,99,1024,4096,131072]:
        for K in [3,20]:
            q=torch.randint(1,K+1,(n,))
            p=torch.randperm(n)
            u=torch.randint(3,(n,)).float()
            z=torch.randn(n)
            base,block,tail,_,_=keys(q,p,K)
            for primary,secondary in [(z,None),(u,None),(u,z),(z,u),(z,torch.zeros_like(z))]:
                x=sorted_order(q,p,primary,secondary,K=K,tiles=4)
                assert torch.equal(x.sort().values,torch.arange(n))
                assert torch.equal(q[x],q[base]) and torch.equal(x[tail],base[tail])
                expect=[]
                bykey=base.numpy();stat=q.numpy()
                left=0
                for j in range(1,K+1):
                    m=int((stat==j).sum())
                    v=bykey[left:left+m]
                    left+=m
                    raw=v[:m//K*K]
                    y=np.sort(raw)
                    y=y[np.argsort(primary.numpy()[y],kind='stable')]
                    if secondary is not None:
                        for start in range(0,len(y),4*K):
                            t=y[start:start+4*K]
                            t[:]=t[np.argsort(secondary.numpy()[t],kind='stable')]
                    expect.extend(y)
                np.testing.assert_array_equal(np.sort(x[~tail].numpy().reshape(-1,K),1),np.sort(np.asarray(expect).reshape(-1,K),1))
                rank=torch.zeros_like(p).scatter_(0,base,torch.arange(n))
                assert torch.all(torch.diff(rank[x[~tail]].reshape(-1,K),dim=1)>0)


def main():
    rng=np.random.default_rng(97249)
    for _ in range(8):
        synthetic(3,[7,4,1],[1,0,2],rng)
        synthetic(4,[5,2,1,1],[0,2,3,1],rng)
        synthetic(4,[1,2,1,0],[1,3,2,0],rng)
    order_test()
    print('24 permutation checks and 50 layout checks passed')


if __name__=='__main__':
    main()

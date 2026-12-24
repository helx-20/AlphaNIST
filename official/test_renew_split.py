from types import SimpleNamespace
import torch
from renew_split import RenewalAudit,ReplacementLog,values,allocate
from light_split import transfer


def main():
    rng=torch.Generator().manual_seed(8008)
    n=4096
    task=torch.arange(n)%5
    w=torch.ones(n)
    w[:63]=.5
    age=torch.ones(n,dtype=torch.long)*5
    origin=torch.rand(n,generator=rng)*2.+.01
    prob=torch.randn(n,3,generator=rng).softmax(1)
    y=values('weighted',prob,None,origin)
    score=values('mixture',prob,prob[:,1],origin)
    cost=values('duration',prob,None,origin,torch.full((n,),16))
    assert torch.equal(cost*16,y) and torch.equal(score,prob[:,1].double())
    for m in [0,1,2,15,40,100]:
        a=age.clone()
        a[n-m:]=0
        p,b=allocate(task,a,w,y,torch.Generator().manual_seed(m))
        z=y.clone()
        z[a==0]=99.
        other,c=allocate((task+2)%5,a,w,z,torch.Generator().manual_seed(m))
        assert len(p.src)==min(m//2,20) and b==c
        assert torch.equal(p.src,other.src) and torch.equal(p.dst,other.dst)
        assert (a[p.dst]==0).all() and (a[p.src]>0).all() and (w[p.src]==1).all()
        assert len(p.src)==len(p.dst.unique())
        assert b==(n-63-m,m,20,len(p.src))
    assert torch.equal(p.src,torch.arange(63,n-100)[y[63:n-100].argsort(descending=True)[:20]])
    slots=torch.arange(n)*2
    root=(8-a)*n+torch.arange(n)
    log=ReplacementLog()
    for t in range(8):
        log.count_starts(t,a if t else 0*a)
    log.record(8,y,p,b,a,slots,root,origin,prob)
    log.count_starts(8,a)
    raw=log.data(9)
    moves=raw['moves']
    assert raw['skipped']==20 and raw['acted']==4096+800
    assert torch.equal(moves[:,8].contiguous().view(torch.float32),origin[p.src])
    assert torch.equal(moves[:,9].contiguous().view(torch.float32),prob[p.src,1])
    assert torch.equal(moves[:,10].contiguous().view(torch.float32),prob[p.src,2])
    gen=RenewalAudit(n,'cpu','unused',method='weighted')
    done=a==0
    st=SimpleNamespace(step=8,rewards=torch.randn(32,n,1),dones=torch.zeros(32,n,1))
    st.dones[7,done,0]=1.
    gen.add(8,task,w,done,done,done)
    gen.inspect(p)
    ids=gen.open(8,task,a,y,w,p,slots,st)
    slots[p.dst]=slots[p.src]
    transfer(w,age,p)
    gen.check_transfer(w,ids,slots,st)
    assert torch.equal(w[p.src]+w[p.dst],torch.ones(len(p.src)))
    st.rewards[7,p.dst[0],0]+=1
    try:
        gen.check_transfer(w,ids,slots,st)
        raise ValueError('accepted rewritten reward')
    except RuntimeError:
        pass
    a.fill_(0)
    p,b=allocate(task,a,torch.ones_like(w),y,rng)
    assert len(p.src)==0 and b==(0,n,0,0)
    print('effective resets, independent destinations, binary mass and prior rewards passed')


if __name__=='__main__':
    main()

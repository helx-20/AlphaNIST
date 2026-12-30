"""Compare production intake to frozen W. Check inclusion over every offset interval."""
import numpy as np
import torch
from wpick_rollout import correction,manifest,selector,split_counts,focus
from pick_select import probabilities,systematic


def case(n,r,step):
    z=np.random.default_rng([45,r,step])
    w=torch.tensor(z.uniform(.02,1.97,size=(4*n,32)),dtype=torch.float32)
    a=z.normal(size=(4*n,32))*z.lognormal(size=(4*n,1))
    value=torch.tensor(z.normal(size=(4*n,32,1)),dtype=torch.float32)
    ret=value+torch.tensor(a[:,:,None],dtype=torch.float32)
    bank=dict(weights=w,values=value,returns=ret)
    tasks=torch.tensor(z.integers(5,size=(4*n,32)))
    fails=torch.tensor(z.random(size=(4*n,32))<.02)
    state=torch.get_rng_state()
    saved=[x.clone() for x in bank.values()]
    aux,pi,ids,u=manifest(bank,step,r)
    assert torch.equal(state,torch.get_rng_state())
    assert all(torch.equal(x,y) for x,y in zip(saved,bank.values(),strict=True))
    expected,_=probabilities(aux.numpy()[:,:3],w.amax(1).double().numpy())
    np.testing.assert_array_equal(pi,expected['W'])
    perm,offset=selector(step,r,n)
    assert offset==u
    assert not np.array_equal(perm,selector(step,1-r,n)[0])
    np.testing.assert_array_equal(ids,systematic(pi,perm,u))
    raw=w[ids].T
    fixed=correction(raw,pi,ids)
    np.testing.assert_array_equal(fixed.numpy(),(raw.numpy()/(4*pi[ids])).astype(np.float32))
    counts=split_counts(tasks,fails,ids)
    assert counts.sum()==4*32*n and counts[0].sum()==n*32
    assert counts[0,1].sum()==fails[ids].sum() and counts[:,1].sum()==fails.sum()
    if n<=64:
        cum=np.cumsum(pi[perm])
        edges=np.unique(np.r_[0.,1.,cum[:-1]%1])
        inclusions=np.zeros(4*n)
        observed=np.zeros(32)
        for left,right in zip(edges[:-1],edges[1:]):
            if right-left<1e-12:
                continue
            use=systematic(pi,perm,.5*(left+right))
            inclusions[use]+=right-left
            observed+=(right-left)*(w.numpy()[use]/(4*pi[use,None])).mean(0)
        np.testing.assert_allclose(inclusions,pi,rtol=0.,atol=1e-10)
        np.testing.assert_allclose(observed,w.double().mean(0),rtol=1e-10)
    for k,v in ((0,0.),(1,np.nan),(2,-1.e9),(3,2.8)):
        corrupt=aux.numpy().copy()
        corrupt[0,k]=v
        try:
            focus(corrupt)
        except AssertionError:
            continue
        raise AssertionError('invalid sufficient statistics accepted')


if __name__=='__main__':
    torch.set_num_threads(2)
    for r in (0,1):
        for n,t in ((16,1),(64,36),(4096,1000),(4096,2000)):
            case(n,r,t)
    print('W sampling, bounds, offset identities, task counts and correction passed')

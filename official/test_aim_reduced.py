"""Stratified ratio bootstrap with unequal numbers of lanes per initial slot."""
import numpy as np
import torch
from probe_stats import intervals
from aim_reduced import estimate,SEED,NAMES,effects
from aim_reduced_source import BASES,STD,spec


def test():
    gen=np.random.default_rng(4774)
    slots=np.tile([2,2,2,4,5,5,8,8,9],(5,5,1))
    y=gen.integers(0,3,slots.shape+(16,))
    d=estimate(y,slots,100)
    x=y==0
    expected=np.stack([np.bincount((3*y[...,j]+y[...,j+1]).ravel(),minlength=9) for j in range(2,16,4)])
    np.testing.assert_array_equal(expected,np.asarray(d['transition']).sum(1).reshape(4,-1))
    rng=np.random.default_rng(SEED)
    out=np.zeros((100,16))
    for b in range(5):
        for t in range(5):
            s=slots[b,t]
            u=np.unique(s)
            pick=rng.choice(u,size=(100,len(u)))
            for i,draw in enumerate(pick):
                a=np.concatenate([x[b,t,s==v] for v in draw],0)
                out[i]+=4*a.mean(0)
    def raw(q):
        p,j,r,h=q.reshape(*q.shape[:-1],4,4).mean(-2).T
        return dict(N=j-p,S=h-r,U=r-p,V=h-j,S_N=(h-j)-(r-p))
    r=intervals(raw(100*x.mean((0,1,2))),raw(out),NAMES)
    np.testing.assert_allclose(d['stats']['critical'],r['critical'])
    for k in NAMES:
        for key in ('pp','se','joint'):
            np.testing.assert_allclose(d['stats']['items'][k][key],r['items'][k][key])
    assert list(BASES[a][0] for a in BASES)==['j76r74','z76r76','j76r78','z76r80']
    p=torch.ones(8)
    q=torch.arange(1.,9.)*.1
    f=torch.arange(14)
    a=spec('c93j74',{STD:p,'f':f},'a',q,'b')
    assert torch.equal(a['actor_state_dict'][STD],q)
    assert torch.equal(a['actor_state_dict']['f'],f)
    a['actor_state_dict'][STD].zero_()
    assert (q>0).all() and (p==1.).all()
    for val in [q[:7],q.double(),q*0.,q*float('nan'),-q,p]:
        try:
            spec('c93j74',{STD:p},'a',val,'b')
        except AssertionError:
            continue
        raise ValueError(val)
    print('OK shared 60%, original names, lane bootstrap, four paired cells, effects and error cases')


if __name__=='__main__':
    test()

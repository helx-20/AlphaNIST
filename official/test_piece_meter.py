"""Inclusion identities, fragment order, cache equivalence and correction coefficients."""
from collections import Counter
from itertools import permutations
from types import SimpleNamespace
import numpy as np
import torch
from balance_feature import Pool
from piece_select import ARMS, LENGTH, layout, systematic, serial, schedule, sequence, unpack
from pick_select import proportional

rng=np.random.default_rng(1250887)
items=list(schedule('formal'))
assert Counter(map(sequence,items))==Counter({k:4 for k in permutations(ARMS)})
assert len(set(map(serial,items+list(schedule('pilot')))))==98


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('accepted malformed input')


def draw(n):
    z=lambda *d:torch.empty((32,n,*d))
    return (SimpleNamespace(step=0,actions=z(8),returns=z(1),values=z(1),advantages=z(1),
                            rewards=z(1),dones=z(1),actions_log_prob=z(),observations={'actor':z(4)},
                            distribution_params=[z(8),z(8)]),
            SimpleNamespace(loss=True,cursor=0,tasks=z(),weights=z(),failed=z()))


def replay(data,ix,y,m):
    n=len(data)//4
    p=Pool()
    p.n=n
    p.count=4
    p.t=32
    st,d=draw(n)
    for j,(key,v) in enumerate(p.entries(st,d)):
        p.bank[key]=torch.arange(4*v.numel(),dtype=v.dtype).reshape(4*n,32,*v.shape[2:])+j
    w,a,f=torch.from_numpy(data).unbind(-1)
    p.bank.update(weights=w,values=torch.zeros_like(a[...,None]),returns=a[...,None],failed=f)
    raw=unpack(st,d,p,ix,y)
    assert st.step==d.cursor==32
    assert torch.equal(raw.T.flatten(),w.flatten()[ix])
    assert torch.equal(d.weights.T.flatten(),torch.from_numpy(y))
    for key,v in p.entries(st,d):
        if key!='weights':
            assert torch.equal(v.transpose(0,1).flatten(0,1),p.bank[key].flatten(0,1)[ix])
    if m in ('R','W'):
        t,h=draw(n)
        p.replay(t,h,ix[::32]//32)
        for (l,x),(k,z) in zip(p.entries(st,d),p.entries(t,h),strict=True):
            assert l==k and (k=='weights' or torch.equal(x,z))
        assert torch.equal(st.advantages,t.advantages)


for rep in range(10):
    n=4096 if rep==9 else 2
    x=rng.normal(size=(4*n,32,3)).astype('f')
    x[:,:,0]=rng.uniform(.2,2.6,(4*n,32))
    x[:,:,2]=rng.integers(0,2,(4*n,32))
    if rep==0:
        x[:,:,1]=0.
    if rep==1:
        x[0,:10,1]*=500
    copy=x.copy()
    for rank in (0,1):
        picked,u=layout(x,items[rep],rank)
        assert np.array_equal(copy,x)
        for m,t in LENGTH.items():
            ix,w,meta=picked[m]
            assert meta['length']==t
            idx=ix.reshape(-1,t)
            assert len(ix)==n*32 and not (idx[:,0]%t).any()
            assert np.all(np.diff(idx,axis=1)==1)
            weight=x[:,:,0].astype(float).reshape(-1,t)
            adv=x[:,:,1].astype(float).reshape(-1,t)
            z=weight.mean(1)*np.linalg.norm(adv-adv.mean(),axis=1)
            z[z==0]=1.e-15
            q=proportional(z,np.maximum(.125,weight.max(1)/11.16)) if m!='R' else np.full(len(z),.25)
            rows=idx[:,0]//t
            np.testing.assert_array_equal(w,(weight[rows]*.25/q[rows,None]).astype('f').ravel())
            if n==4096:
                continue
            replay(x,ix,w,m)
            if rep>3:
                continue
            order=rng.permutation(len(q))
            breaks=np.unique(np.r_[0.,1.,np.cumsum(q[order])%1])
            inc=np.zeros(len(q))
            for left,right in zip(breaks[:-1],breaks[1:],strict=True):
                if right-left<1.e-12:
                    continue
                subset=systematic(q,order,(left+right)/2)
                inc[subset]+=right-left
            np.testing.assert_allclose(inc,q,atol=1.e-10)
            np.testing.assert_allclose(weight*(inc/q)[:,None],weight,atol=1.e-10)
x[0,0,0]=2.8
reject(layout,x,items[0],0)
reject(layout,x.astype(float),items[0],0)
reject(serial,items[-1]+1)
print('98 seeds, 24 permutations, exact offset integration, frozen 32-step replay and two full pools passed')

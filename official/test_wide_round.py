"""CPU checks for per-window copies, concatenation, inverse factors, draw law and pairing."""
import torch
from types import SimpleNamespace
from tensordict import TensorDict
import wide_round_draw as r

def simulate(kind,size,seed):
    m=r.SCALE[kind]
    n=size*4*m
    w=torch.ones(n,dtype=torch.double)
    if kind!='pz':
        w+=torch.arange(n,dtype=torch.double)/n
    def update(j):
        return torch.arange(n,dtype=torch.double)*j
    rows=list(r.choices(kind,n,torch.Generator().manual_seed(seed),w,update,size))
    assert len(rows)==20
    gen=torch.Generator().manual_seed(seed)
    ids=torch.stack([x for x,b,e in rows])
    if kind=='pz':
        assert torch.equal(ids,torch.randperm(n,generator=gen).reshape(4,-1).repeat(5,1))
    for j,(x,b,e) in enumerate(rows):
        assert e.item()<1.e-6
        if kind=='pz':
            assert (b==1.).all()
            continue
        norm=update(j)
        q=.9*norm/norm.sum()+.1/n if j else torch.ones_like(norm)/n
        u=torch.rand(size,dtype=torch.double,generator=gen)
        assert torch.equal(torch.searchsorted(q.cumsum(0),u,right=True),x)
        assert torch.allclose(q[x]*b*n,w[x],rtol=1.e-6)
        assert torch.allclose((q*(w/(n*q))*norm).sum(),(w*norm).mean(),rtol=1.e-10)
    return ids

for size in (4,16,64):
    first=[]
    for kind in r.ARMS:
        p=simulate(kind,size,27)
        assert torch.equal(p,simulate(kind,size,27)) and not torch.equal(p,simulate(kind,size,28))
        if kind!='pz':
            first.append(p[0])
    assert torch.equal(first[0],first[1]//2) and torch.equal(first[0],first[2]//4)

r.N=32
st=SimpleNamespace()
for j in range(4):
    x=torch.arange(32).view(4,8,1)+32*j
    st.observations=TensorDict({'actor':x,'critic':x+100},batch_size=(4,8),device='cpu')
    st.actions=st.values=st.advantages=st.returns=st.actions_log_prob=x
    st.distribution_params=x,x+10
    r.HOLD.append(r.view(st,True))
    x.fill_(-1)
for m in (1,2,4):
    a=r.concatenate(r.HOLD,m)
    x=torch.arange(128-32*m,128).view(-1,1)
    assert torch.equal(x,a['actions']) and torch.equal(x,a[0]) and torch.equal(x+10,a[1])
    assert torch.equal(x,a['observations']['actor']) and torch.equal(x+100,a['observations']['critic'])

for n in (131072,262144,524288):
    a=torch.arange(n,dtype=torch.double)
    for g in (a,0*a,(a%211==0).double()*1.e8):
        cdf,q=r.proposal(g)
        assert cdf[-1]==1. and torch.equal(cdf,r.proposal(g)[0]) and q.min()>=.999*.1/n
        target=.1/n+.9*g/g.sum() if g.max()>0 else torch.ones_like(g)/n
        assert torch.max(abs(q-target))<2.e-14

print('NORM_ROUND_OK',list(r.ARMS),'block scan')

import torch
from norm_round_draw import choices

for size in (16,64,256):
    w=torch.ones(size,dtype=torch.double)
    def take(kind,s):
        gen=torch.Generator().manual_seed(s)
        rows=list(choices(kind,size,gen,w,lambda j:torch.arange(size,dtype=torch.double)+j))
        assert len(rows)==20
        out=torch.stack([x for x,b,e in rows])
        assert tuple(out.shape)==(20,size//4)
        for j,(x,b,e) in enumerate(rows):
            assert e.item()<1.e-6
            if kind=='n':
                norm=torch.arange(size,dtype=torch.double)+j
                q=.9*norm/norm.sum()+.1/size
                assert torch.allclose(q[x]*b*size,torch.ones_like(q[x]),rtol=1.e-6)
            else:assert torch.equal(b,torch.ones_like(b))
        return out
    for arm in 'pun':
        p=take(arm,27)
        assert torch.equal(p,take(arm,27)) and not torch.equal(p,take(arm,28))
        if arm=='p':
            assert torch.equal(p,p[:4].repeat(5,1))
            assert (torch.bincount(p.flatten())==5).all()
        else:assert not torch.equal(p,p[:4].repeat(5,1))
print('NORM_ROUND_OK')

"""Coupled-order invariants and direct comparison to the sealed 4- and 20-batch implementations."""
from types import SimpleNamespace
from unittest.mock import patch
import os
import torch
import clean_four,clean_twenty
from clean_schedule import arrange,ARMS,generator


def run():
    torch.set_num_threads(2)
    gen=torch.Generator().manual_seed(6343)
    for n in (60,131072):
        st=SimpleNamespace()
        order=torch.randperm(n,generator=gen)
        mass=(.02+1.98*torch.rand(n,generator=gen)).double()
        g=torch.randn(n//4,4,7,generator=gen,dtype=torch.float64)
        g[:1]=0
        q=g@g.mT
        rng=torch.get_rng_state()
        book,meta=arrange(q,mass,order,612)
        assert torch.equal(rng,torch.get_rng_state()) and meta[0]>=meta[1]
        assert ARMS==tuple(book)
        ids=book['same'][0]
        assert torch.equal(ids,order.reshape(4,-1).repeat(5,1))
        assert torch.equal(ids[:4],book['fresh'][0][:4])
        assert torch.equal(book['fresh'][0].reshape(5,-1).sort(1)[0],torch.arange(n).expand(5,n))
        assert all(torch.equal(book['phase'][0].sort(0).values,book[k][0].sort(0).values)
                   for k in ('mix','minimum'))
        for key,lib,f in [('four',clean_four,clean_four.resample),('phase',clean_twenty,clean_twenty.organize)]:
            d=SimpleNamespace(st=st,seed=910080,alg=SimpleNamespace(actor=None,entropy_coef=.006),
                              failed=torch.zeros(n,dtype=torch.bool),gen=torch.Generator().manual_seed(612))
            with patch.object(lib,'measure',return_value=q),patch.dict(os.environ,{'CLEAN_METHOD':'both'}):
                out,w=f(d,order,mass)
            if key=='four':
                out=out.repeat(5)
            assert torch.equal(out,book[key][0].flatten()) and torch.equal(w.float(),book[key][1])
    print('CLEAN_SCHEDULE',n,ARMS)


if __name__=='__main__':
    run()

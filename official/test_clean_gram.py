"""Replay every recorded phase and recompute all eight entries of the pass summary."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import torch
from clean_gram import record,CUTS
from clean_twenty import allocate,schedule,accounting


def check(doc,rank,step):
    assert doc['seed']==rank and doc['step']==step and step in CUTS
    q=doc['gram']
    assert q.dtype==torch.float64 and q.shape==(32768,4,4) and torch.isfinite(q).all()
    assert torch.allclose(q,q.transpose(1,2),atol=1.e-6,rtol=1.e-5)
    v=q.diagonal(dim1=1,dim2=2).clamp_min(0)
    n=doc['counts'].long()
    assert n.min()>=1 and n.max()<=17 and (n.sum(1)==20).all()
    # Compare costs, as tied allocations need not be identical on CPU and GPU.
    c=allocate(v)
    torch.testing.assert_close((v/n).sum(1),(v/c).sum(1),atol=1.e-12,rtol=1.e-10)
    local=schedule(n,doc['offset'].long())
    z=accounting(q,n.double()/20.,local[:,:4])
    torch.testing.assert_close(z,doc['summary'],rtol=1.e-9,atol=1.e-11)
    return z


def test():
    torch.set_num_threads(2)
    gen=torch.Generator().manual_seed(742)
    q=torch.randn(32768,4,3,generator=gen,dtype=torch.float64)
    q=q@q.transpose(1,2)
    n=allocate(q.diagonal(dim1=1,dim2=2))
    x=torch.randint(20,(len(n),1),generator=gen)
    local=schedule(n,x)
    s=accounting(q,n.double()/20.,local[:,:4])
    with TemporaryDirectory() as d:
        old=os.environ.get('NIST_TARGET_DIR')
        try:
            os.environ['NIST_TARGET_DIR']=d
            a,b=torch.random.get_rng_state(),gen.get_state()
            for i in (1,2):
                record(SimpleNamespace(seed=910080),i,q,n,x,s)
            assert torch.equal(a,torch.random.get_rng_state()) and torch.equal(b,gen.get_state())
            file,=Path(d).glob('*')
            doc=torch.load(file,weights_only=True)
            check(doc,80,1)
            assert torch.equal(doc['gram'],q) and torch.equal(doc['counts'].long(),n)
            for k in ('counts','offset','summary','gram'):
                z=doc[k]
                before=z.clone()
                z.fill_(255)
                try:
                    check(doc,80,1)
                except (AssertionError,RuntimeError):
                    pass
                else:
                    raise AssertionError(k)
                z.copy_(before)
            print('QUARTET_REPLAY_OK')
        finally:
            if old is None:del os.environ['NIST_TARGET_DIR']
            else:os.environ['NIST_TARGET_DIR']=old


if __name__=='__main__':test()

"""Same design as the frozen equal arm. Enumerate every offset for each schedule."""
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
import torch
import equal_high as e

w=Path(sys.argv[1])
d,m,_=e.config(w,e.PARENTS[1])
torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    p=Path(tmp)
    e.write(p/'pkg',d,'version.sha')
    e.write(p/'check',m,'files.sha')
    sys.path[:0]=[str(p/'pkg/core'),str(p/'check')]
    import global_draw as gd
    import global_reconcile as gr
    from global_quota import layout
    torch.manual_seed(139038)
    observed=0
    for n in (8,32,40,96,1024,gd.N):
        gd.N=gr.N=n
        wgt=torch.rand(n,dtype=torch.float64)*1.9+.1
        order=torch.randperm(n)
        vec=torch.randn(n,6,dtype=torch.float64)
        v=vec.view(-1,4,6)
        fail=torch.arange(n)%11==0
        def pick(q):
            drawer=NS(gen=torch.Generator().manual_seed(1209477+n),st=None,seed=96,failed=fail,
                      alg=NS(actor=None,gpu_world_size=4,entropy_coef=.006,num_learning_epochs=5,num_mini_batches=4))
            with patch('global_draw.measure',return_value=q),patch('global_draw.dist.is_initialized',return_value=True),patch('global_draw.dist.get_world_size',return_value=4):
                sel,norm=gd.organize(drawer,order,wgt,4)
            return sel,norm,drawer.ledger[0]
        q=v@v.mT
        if n<4096*32:
            gen=torch.Generator().manual_seed(1209477+n)
            count=torch.randperm(n,generator=gen)%2+2
            offset=torch.randint(20,(),generator=gen)
            h=torch.zeros(75,dtype=torch.float64)
            sel=layout(count,order,offset,8).flatten()
            norm,err=gd.weights(wgt,count,8)
            h[60:73]=gd.metrics(q,count,8)
            h[74]=offset
        else:
            sel,norm,h=pick(q)
            a,b,_=pick(torch.zeros_like(q))
            assert torch.equal(sel,a) and torch.equal(norm,b)
        count=sel.bincount(minlength=n)
        assert (count==2).sum()==(count==3).sum()==n//2
        torch.testing.assert_close(h[71:73],torch.ones(2,dtype=h.dtype)/6)
        truth=(vec*wgt[:,None]).mean(0)
        ids=torch.stack([layout(count,order,torch.tensor(j),8) for j in range(20)])
        assert torch.equal(ids[h[74].long()].flatten(),sel)
        assert (ids.sort(-1).values.diff(dim=-1)>0).all()
        actual=(vec*norm.double()[:,None])[ids].mean(2)
        torch.testing.assert_close(actual.mean(0),truth.expand(20,-1),atol=3.e-8,rtol=1.e-6)
        torch.testing.assert_close(actual.mean(1),truth.expand(20,-1),atol=3.e-8,rtol=1.e-6)
        if n<4096*32:
            continue
        rows=torch.zeros((int(fail.sum()),7),dtype=torch.float64)
        rows[:,0]=torch.where(fail)[0]
        rows[:,6]=count[fail]
        cov={'rows':rows,'step_draws':torch.tensor([[0,0,n]])}
        def validate(h):
            gr.measures({'stats':h[None,:],'tick':32,'ranks':4},cov,1,4)
        validate(h)
        for k in (0,1,2,3,71,72,73,74):
            broken=h.clone()
            broken[k]+=21
            try:
                validate(broken)
            except AssertionError:
                observed+=1
            else:
                raise AssertionError(k)
    assert observed==8
    print('EQUAL_TEST sizes 6 offsets 120 corruptions',observed,flush=True)
    sys.argv=['test_global_train.py','4']
    import test_global_train

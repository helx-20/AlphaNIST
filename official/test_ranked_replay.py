"""Check matched sample multisets at real batch size and the scale-gradient observer on CPU."""
import torch
from unittest.mock import patch
from types import SimpleNamespace as NS
from ranked_draw import ARMS,POOL,book
from ranked_hook import batches,HOLD
from ranked_gauge import Gauge


def test_draw():
    torch.manual_seed(25197)
    n=131072
    inputs=[]
    vec=torch.randn(4*n,3,dtype=torch.float64)
    full=torch.arange(4*n)
    for j,row in enumerate(vec.view(4,n,-1)):
        row[::13]*=10.
        inputs.append((row.square().sum(1),row[:,1],row[:,2]))
    original=torch.get_rng_state().clone()
    a,proof=book(inputs,12000)
    b,_=book(inputs,12000)
    c,_=book(inputs,12032)
    assert torch.equal(original,torch.get_rng_state())
    assert proof.shape==(8,3) and proof[:,2].max()<1.e-7
    HOLD['sets']=[]
    for f in full.split(n):HOLD['sets'].append({'observations':f,'values':f+11,0:f,1:f+2})
    bound=0.
    for k,m in zip(ARMS,POOL,strict=True):
        pick,w=a[k]
        assert torch.equal(pick,b[k][0]) and not torch.equal(pick,c[k][0])
        active=list(batches(NS(Batch=NS),pick,w)(4,5))
        assert len(active)==20
        total=[]
        for j,x in enumerate(active):
            ix=x.observations
            assert torch.equal(ix,pick[j]) and torch.equal(x.values,ix+11)
            assert torch.equal(ix,x.old_distribution_params[0]) and torch.equal(ix+2,x.old_distribution_params[1])
            assert torch.equal(w[ix],x.loss_weight)
            total.append((vec[ix]*x.loss_weight.double()[:,None]).mean(0))
        e=(torch.stack(total).mean(0)-vec[:m*n].mean(0)).abs().max()
        bound=max(float(e),bound)
        assert e<5.e-9
    HOLD.clear()
    print('DRAW_OK',len(a),len(inputs),n,bound)


def test_gauge():
    s=torch.nn.Parameter(torch.arange(8)*.01+.02)
    alg=NS(actor=NS(distribution=NS(std_param=s,std_range=(.01,10.))),entropy_coef=.006)
    ids=torch.arange(40).view(20,2)
    g=Gauge(alg,ids,torch.ones(40))
    with torch.no_grad():
        for i in range(20):
            s.grad=torch.ones(8)*((-1.)**i)
            g.reduced()
            s.grad.mul_(.5)
            s.sub_(s.grad*.001)
            g.moved()
    with patch('ranked_gauge.dist.all_reduce',lambda w:w.mul_(2)),patch('ranked_gauge.dist.get_world_size',lambda:2):
        z=torch.tensor(g.read(),dtype=torch.float64)
    assert z.shape==(20,7) and torch.equal(z[1:,0],z[:-1,1])
    assert (z[:,2]==2*z[:,3]).all() and (z[:,4]==1.).all()
    torch.testing.assert_close(z[:,2],z[:,5]+z[:,6])
    torch.testing.assert_close(z[:,5],-.006/z[:,0])
    print('GAUGE_OK',len(z))


if __name__=='__main__':
    torch.set_num_threads(2)
    test_draw()
    test_gauge()

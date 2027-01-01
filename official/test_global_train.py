"""Run the built minibatch generator and coverage recorder together on each full-sized rank."""
from types import SimpleNamespace as NS
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import torch
from risk_coverage import Coverage
from risk_draw import RiskDraw
from global_draw import N

r=int(sys.argv[1])
assert r in (2,4)
torch.set_num_threads(2)
torch.manual_seed(84309)
s=(32,4096)
truth=[]
actual=[]
for rank in range(r):
    ids=torch.arange(N).reshape(s)
    st=NS(num_transitions_per_env=32,num_envs=4096,device='cpu',training_type='rl',
          observations=ids,actions=ids,values=ids,advantages=ids,returns=ids,
          actions_log_prob=ids,distribution_params=(ids,ids),Batch=NS)
    vec=torch.randn(N,5,dtype=torch.float64)
    wt=(torch.rand(s)*1.98+.01) if rank%2 else torch.ones(s)
    vec[::7]*=10.
    g=vec.view(-1,4,5)*wt.double().view(-1,4,1)
    gram=g@g.mT
    failed=ids%31==5
    with TemporaryDirectory() as d:
        f=Path(d)/f'coverage-control-{80+rank}.pt'
        c=Coverage(st,f,True)
        rd=RiskDraw(st,910080+rank,coverage=c,loss=True)
        rd.alg=NS(actor=None,gpu_world_size=r,entropy_coef=.006,num_mini_batches=4,num_learning_epochs=5)
        for j in range(32):
            rd.record(ids[j],wt[j],failed[j])
            c.record(j+1,ids[j],failed[j],failed[j])
        with patch('global_draw.measure',return_value=gram),patch('global_draw.dist.is_initialized',return_value=True),patch('global_draw.dist.get_world_size',return_value=r):
            batches=list(rd.batches(4,5))
        assert len(batches)==20 and rd.cursor==0 and rd.total==20*65536//r
        assert len(rd.ledger)==1 and rd.ledger[0].shape==(75,)
        assert rd.counts[:,0].sum()==rd.total and round(float(rd.trace[0][-1]))==int(rd.counts[:,1].sum())
        outcome=[]
        for b in batches:
            ix=b.observations
            assert len(ix)==65536//r and len(ix.unique())==len(ix)
            for v in (b.actions,b.values,b.advantages,b.returns,b.old_actions_log_prob,*b.old_distribution_params):
                assert torch.equal(ix,v)
            outcome.append((vec[ix]*b.loss_weight[:,None]).mean(0))
        truth.append((wt.double().flatten()[:,None]*vec).mean(0))
        actual.append(torch.stack(outcome))
        c.save(32)
        v=torch.load(f,weights_only=True)['rows']
        torch.testing.assert_close(v[:,4],v[:,5]*v[:,6]*(2*r/20.),rtol=1.e-7,atol=1.e-12)
        assert (v[:,6]>0).all() and v[:,6].sum()==rd.counts[:,1].sum()
        print('EXPOSURE',rank,len(v),float(v[:,6].sum()))
x=torch.stack(actual).mean((0,1))
y=torch.stack(truth).mean(0)
torch.testing.assert_close(x,y,atol=2.e-9,rtol=1.e-6)
print('UNCENTERED',r,N*r,'MINI',len(batches[0].advantages)*r,'MAXERR',float((x-y).abs().max()))

"""At full rank size, verify all 20 batch positions and each recovered per-sample coefficient."""
import torch,json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch
from global_draw import N
from risk_draw import RiskDraw
from risk_coverage import Coverage
from global_reconcile import measures,totals


def check(r,kind):
    assert r in (2,4,8) and N==131072
    torch.set_num_threads(2)
    torch.manual_seed(250140)
    shape=(32,4096)
    actor=NS(distribution=NS(std_param=torch.linspace(.035,.15,8),std_range=(.01,10.)))
    q=actor.distribution.std_param
    trials=[]
    reference=[]
    ledger=[]
    err=0.
    with TemporaryDirectory() as root:
        for rank in range(r):
            tag=Path(root)/f'coverage-{rank}.pt'
            ids=torch.arange(N).view(shape)
            mu=torch.randn(*shape,8)
            adv=torch.randn(*shape)
            adv[:,::110]*=14.
            std=q.expand_as(mu)
            act=mu+std*torch.randn_like(mu)
            flags=adv<-4.
            st=NS(num_transitions_per_env=32,num_envs=4096,device='cpu',training_type='rl',
                  observations=ids,actions=act,values=ids,advantages=adv,returns=ids,
                  actions_log_prob=ids,distribution_params=(mu,std),Batch=NS)
            wt=torch.ones(shape) if rank%2==0 else torch.rand(shape)*1.99+.01
            w=wt.double().flatten()
            vec=torch.randn(N,8,dtype=torch.float64)*adv.double().flatten()[:,None]
            a=vec.view(-1,4,8)*w.view(-1,4,1)
            gram=a@a.mT
            c=Coverage(st,tag,True)
            rd=RiskDraw(st,910096+rank,coverage=c,loss=True)
            rd.alg=NS(actor=actor,gpu_world_size=r,entropy_coef=.006,num_mini_batches=4,num_learning_epochs=5)
            for j in range(32):
                rd.record(ids[j],wt[j],flags[j])
                c.record(j+1,ids[j],flags[j],flags[j])
            with patch('global_draw.measure',return_value=gram),patch('global_draw.dist.is_initialized',return_value=True),patch('global_draw.dist.get_world_size',return_value=r):
                b=list(rd.batches(4,5))
            assert len(b)==20 and not rd.cursor and rd.total==20*65536//r
            assert len(rd.ledger)==1 and rd.ledger[0].shape==(75,)
            assert rd.counts[:,0].sum()==rd.total and round(float(rd.trace[0][-1]))==int(rd.counts[:,1].sum())
            m=torch.stack([x.observations for x in b])
            assert m.shape==(20,65536//r) and (m.sort(1).values.diff(dim=1)>0).all()
            count=torch.bincount(m.flatten(),minlength=N)
            assert r==8 and kind=='even'
            assert torch.bincount(count).tolist()==[0,3*N//4,N//4]
            recovered=torch.zeros_like(w)
            for j,x in enumerate(b):
                i=m[j]
                assert torch.equal(i,x.values) and torch.equal(i,x.returns) and torch.equal(i,x.old_actions_log_prob)
                assert torch.equal(act.flatten(0,1)[i],x.actions) and torch.equal(adv.flatten()[i],x.advantages)
                for attr,col in zip(x.old_distribution_params,(mu,std),strict=True):
                    assert torch.equal(attr,col.flatten(0,1)[i])
                recovered.index_add_(0,i,x.loss_weight.double()*(2*r/20))
            torch.testing.assert_close(w,recovered,rtol=1.e-7,atol=1.e-12)
            err=max(err,float(((recovered-w)/w).abs().max()))
            c.save(32)
            v=torch.load(tag,weights_only=True)
            h=v['rows']
            torch.testing.assert_close(h[:,4],h[:,5]*h[:,6]*(2*r/20.),rtol=1.e-7,atol=1.e-12)
            assert (count[h[:,0].long()]==h[:,6]).all() and h[:,6].sum()==rd.counts[:,1].sum()
            rec=measures(dict(tick=32,ranks=r,stats=torch.stack(rd.ledger)),v,1,r)
            ledger.append(rec)
            trials.append(torch.stack([(vec[x.observations]*x.loss_weight.double()[:,None]).mean(0) for x in b]))
            reference.append((w[:,None]*vec).mean(0))
    data=totals(ledger)
    assert data['layout']==kind and data['rollout_rows']==r*N and data['batch_rows']==65536
    assert data['uses'][:2]==[786432,262144] and sum(data['uses'][2:])==0
    assert sum(data['uses'])==r*N and sum(x*i for i,x in enumerate(data['uses'],1))==20*65536
    x=torch.stack(trials).mean((0,1))
    y=torch.stack(reference).mean(0)
    torch.testing.assert_close(x,y,atol=3.e-9,rtol=1.e-6)
    print('WIDE_TRIAL',r,kind,r*N,65536,err,float((x-y).abs().max()),flush=True)


if __name__=='__main__':check(int(sys.argv[1]),sys.argv[2])

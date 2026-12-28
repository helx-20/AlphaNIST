"""Select complete rollout columns before the unmodified PPO update."""
import numpy as np
import torch
from balance_pool import staged,partitions
from balance_feature import Pool,Feature
from target_training import fingerprint

N=4096
T=32
CHOICES=('balance','shuffle')


def number(step):
    # Common to both ranks, distinct from either rank's assignment randomness.
    return int(np.random.default_rng([977512,step]).integers(4))


def local(step,rank):
    assert step>=1 and rank in (0,1)
    return 10000000+100*step+19*rank


def indices(pick,step,n=N,t=T):
    p=torch.as_tensor(pick,dtype=torch.long)
    assert p.shape==(n,) and len(p.unique())==n and p.min()>=0 and p.max()<4*n
    base=(step-1)*4*n*t
    return base+(p//n*t+torch.arange(t)[:,None])*n+p%n


def counts(tasks,failed,order):
    assert tasks.ndim==2 and tasks.shape==failed.shape and tasks.shape[0]==order.size
    n=tasks.shape[0]
    assert order.shape==(4,n//4) and np.array_equal(np.sort(order.ravel()),np.arange(n))
    assert tasks.min()>=0 and tasks.max()<=4 and failed.dtype==torch.bool
    k=tasks.long()+5*failed.long()
    return torch.stack([torch.bincount(k[ids].reshape(-1),minlength=10).reshape(2,5) for ids in order])


class TrainingPool(Pool):
    """The birth and slot metadata follow the selected columns. Live lane roots stay in place."""
    def entries(self,st,draw):
        yield from super().entries(st,draw)
        for k in ('slots','roots','safe'):
            yield 'audit_'+k,getattr(draw.coverage,k)

    @torch.inference_mode()
    def replay(self,st,draw,ids):
        # Some RSL versions initialize the distribution storage lazily under inference mode.
        super().replay(st,draw,ids)

    @torch.inference_mode(False)
    @torch.no_grad()
    def keep_and_clear(self,st,draw):
        assert draw.coverage.ticks==(self.round*4+self.count+1)*T
        self.keep(st,draw)
        st.clear()
        draw.cursor=0

    @torch.no_grad()
    def confirm(self,st,draw,ids):
        ix=torch.from_numpy(ids)
        for k,x in self.entries(st,draw):
            expected=self.bank[k].index_select(0,ix).transpose(0,1).to(x.device)
            assert x.shape==expected.shape and x.dtype==expected.dtype
            torch._assert_async((x==expected).all(),'selected column mismatch '+k)
        a=st.returns-st.values
        assert torch.isfinite(a).all() and torch.equal(st.advantages,(a-a.mean())/(a.std()+1e-8))


class Intake:
    def __init__(self,alg,draw,trial,rank,method,path):
        assert method in CHOICES and rank in (0,1)
        assert draw.loss and draw.st is alg.storage and draw.coverage is not None
        st=alg.storage
        assert st.num_envs==N and st.num_transitions_per_env==T and trial.name=='growplain'
        self.draw=draw
        self.alg=alg
        self.trial=trial
        self.rank=rank
        self.method=method
        self.path=path
        self.history=[]
        self.pool=TrainingPool()
        self.pool.round=0

    def collect(self,obs,act,step):
        # Run three additional rollouts before the runner collects the fourth.
        alg=self.alg
        assert torch.is_inference_mode_enabled()
        assert not self.pool.count and self.draw.cursor==alg.storage.step==0
        for j in range(3):
            for _ in range(T):
                action=act(obs)
                obs,reward,done,extra=step(action)
                alg.process_env_step(obs,reward,done,extra)
            alg.compute_returns(obs)
            self.pool.keep_and_clear(alg.storage,self.draw)
        return obs

    @torch.no_grad()
    def choose(self,ticks):
        alg,draw,pool=self.alg,self.draw,self.pool
        step=len(self.history)+1
        assert not torch.is_inference_mode_enabled() and ticks==4*T*step and pool.count==3
        assert alg.pool_update==step-1
        st=alg.storage
        pool.keep_and_clear(st,draw)
        cover=draw.coverage
        roots=cover.root.clone()
        cpu=torch.get_rng_state()
        gpu=torch.cuda.get_rng_state()
        plan=Feature(alg.actor)
        seed=local(step,self.rank)
        state=[(p,p._version,p.grad) for m in (alg.actor,alg.critic) for p in m.parameters()]
        raw=[]
        err=[]
        for j in range(4):
            pool.replay(st,draw,np.arange(N)+N*j)
            _,z,e=plan.fixed(alg,draw,pool,True)
            raw.append(z)
            err.append(e)
            st.clear()
            draw.cursor=0
        feat,dim=staged(torch.cat(raw),pool.aux())
        orders,score=partitions(feat,dim,seed+10)
        assert all(p._version==v and p.grad is g for p,v,g in state)
        assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
        order=orders[self.method]
        groups=counts(pool.bank['tasks'],pool.bank['failed'],order)
        j=number(step)
        pick=order[j]
        idx=indices(pick,step)
        pool.replay(st,draw,pick)
        pool.confirm(st,draw,pick)
        assert torch.equal(roots,cover.root) and cover.ticks==ticks
        cover.source_index=idx.to(roots.device)
        assert int(draw.failed.sum())==groups[j,1].sum().item()
        assert (cover.source_index>=cover.roots).all()
        assert (cover.source_index-cover.roots).remainder(N).eq(0).all()
        stats=dict(step=step,seed=seed,which=j,orders=torch.tensor(order,dtype=torch.int32),
                   groups=groups,error=err,dim=dim,scores=score,weight=float(draw.weights.double().sum()),
                   avg=pool.avg,sd=pool.sd,mass=pool.mass)
        if step==1 or self.trial.updates<=36 or step%100==0:
            stats['proof']=fingerprint([pool.bank[k] for k in ('actions','actions_log_prob','returns','weights','audit_roots','audit_slots','failed')])
            stats['used']=fingerprint([st.actions,st.actions_log_prob,st.returns,draw.weights,cover.roots,cover.slots,draw.failed])
        self.history.append(stats)
        self.pool=TrainingPool()
        self.pool.round=step

    def finish(self,ticks):
        n=len(self.history)
        assert n==self.trial.updates and n*4*T==ticks and not self.pool.count
        assert self.alg.pool_update==n
        with (self.path/f'groups-{self.rank}.pt').open('xb') as f:
            torch.save(dict(updates=n,ticks=ticks,rank=self.rank,method=self.method,rows=self.history),f)
        print('GROUP_TRAIN_END',self.rank,n,ticks,self.method,flush=True)

from types import SimpleNamespace as Obj
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import torch
import numpy as np
from test_balance_feature import Small,Obs
import packet_rollout as pr


def trial(method,path,n=64,t=32):
    torch.manual_seed(701)
    actor=Small()
    s=Obj(step=0,num_transitions_per_env=t,num_envs=n,clear=lambda:setattr(s,'step',0))
    s.observations=Obs(a=torch.empty(t,n,37))
    s.actions=torch.empty(t,n,8)
    s.distribution_params=(torch.empty_like(s.actions),torch.empty_like(s.actions))
    for k in ('returns','values','advantages','actions_log_prob','dones','rewards'):
        setattr(s,k,torch.empty(t,n,1))
    z=Obj(ticks=0,root=torch.arange(n),roots=torch.zeros(t,n,dtype=torch.long),
          slots=torch.zeros(t,n,dtype=torch.long),safe=torch.zeros(t,n,dtype=torch.bool))
    w=Obj(st=s,cursor=0,weights=torch.ones(t,n),tasks=z.slots.clone(),failed=z.safe.clone(),
          coverage=z,loss=True)
    def act(obs):
        assert s.step==w.cursor
        a=actor(obs)
        s.observations['a'][s.step]=obs['a']
        s.actions[s.step]=a
        s.distribution_params[0][s.step]=actor.output_mean
        s.distribution_params[1][s.step]=actor.output_std
        s.actions_log_prob[s.step,:,0]=actor.get_output_log_prob(a)
        return a
    def envstep(a):
        i=w.cursor
        z.slots[i]=z.ticks*n+torch.arange(n)
        z.roots[i]=z.root
        z.safe[i]=torch.rand(n)<.02
        w.failed[i]=z.safe[i]
        w.tasks[i]=z.slots[i]%5
        w.weights[i].uniform_(.05,2.)
        z.ticks+=1
        z.root[z.safe[i]]=z.slots[i,z.safe[i]]+n
        w.cursor+=1
        return Obs(a=torch.randn(n,37)),torch.randn(n),z.safe[i],{}
    def process(obs,reward,done,extra):
        s.rewards[s.step,:,0]=reward
        s.dones[s.step,:,0]=done.float()
        s.values[s.step].fill_(.5)
        s.step+=1
    def ret(obs):
        s.returns.copy_(s.rewards)
    alg=Obj(storage=s,actor=actor,entropy_coef=.006,critic=torch.nn.Linear(1,1),pool_update=0,
            process_env_step=process,compute_returns=ret)
    p=pr.Intake(alg,w,Obj(updates=2,name='growplain'),0,method,path)
    obs=Obs(a=torch.randn(n,37))
    for step in (1,2):
        with torch.inference_mode():
            obs=p.collect(obs,act,envstep)
            assert z.ticks==128*step-32
            for _ in range(t):
                obs,r,d,e=envstep(act(obs))
                process(obs,r,d,e)
            ret(obs)
        cpu=torch.get_rng_state()
        p.choose(z.ticks)
        assert cpu.equal(torch.get_rng_state()) and torch.equal(z.source_index,z.slots)
        assert torch.equal(s.rewards,s.returns) and s.step==w.cursor==t
        assert z.ticks==step*128 and s.dones.sum()==w.failed.sum()
        assert torch.isclose(s.advantages.std(),torch.ones(()))
        assert all(x.grad is None for x in actor.parameters())
        s.clear()
        w.cursor=0
        alg.pool_update=step
    p.finish(256)
    return torch.load(path/'groups-0.pt',weights_only=False)['rows']


def test():
    torch.set_num_threads(1)
    for step in (1,2,1000,2000):
        y=np.arange(4*4096).reshape(4,4096)
        u=torch.cat([pr.indices(ii,step).flatten() for ii in y])
        assert torch.equal(u,torch.arange(len(u))+(step-1)*len(u))
        assert 0<=pr.number(step)<4
    try:
        pr.indices(np.zeros(4096,dtype=np.int64),1)
    except AssertionError:
        pass
    else:
        raise AssertionError('duplicate')
    fn=pr.indices
    with ExitStack() as c:
        c.enter_context(patch.object(pr,'N',64))
        c.enter_context(patch.object(pr,'indices',lambda p,j:fn(p,j,64)))
        c.enter_context(patch.object(torch.cuda,'get_rng_state',torch.get_rng_state))
        x,y=[trial(m,Path(c.enter_context(TemporaryDirectory()))) for m in pr.CHOICES]
        for a,b in zip(x,y,strict=True):
            assert a['proof']==b['proof'] and a['which']==b['which'] and a['scores']==b['scores']
            assert a['used']!=b['used'] and torch.equal(a['groups'].sum(0),b['groups'].sum(0))
            assert a['groups'].sum()==8192
    print('4x32 two updates, source indices, intact columns, selection and RNG passed')


if __name__=='__main__':
    test()

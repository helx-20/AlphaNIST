"""Exact 0/-1 rewards, timeout finality and value-head migration."""
from types import SimpleNamespace as Obj
from itertools import product
import torch
from torch import nn
from failure_only import failure,configure,initialize,Ledger


def test():
    def success_reward():
        pass
    original=Obj(func=success_reward,weight=25.,params={})
    cfg=Obj(rewards=Obj(success_reward=original,solver_fault_reward=object(),joint_effort=object()),
            sim=Obj(dt=.01),decimation=4,episode_length_s=14.,seed=66,is_finite_horizon=False)
    configure(cfg)
    assert list(cfg.rewards)==['failure','solver_fault_reward'] and cfg.is_finite_horizon
    assert original.weight==25. and original.func is success_reward
    # Include simultaneous safety, success and time-limit flags.
    flags=torch.tensor(list(product((False,True),repeat=5))).repeat(128,1)
    keys=('abnormal','assembly_contact_force','oob','success','time_out')
    raw=Obj(cfg=cfg,termination_manager=Obj(get_term=dict(zip(keys,flags.T,strict=True)).get),
            reward_manager=Obj(active_terms=list(cfg.rewards)))
    term=cfg.rewards['failure']
    rew=term.func(raw)*term.weight*(cfg.sim.dt*cfg.decimation)
    done=flags.any(1)
    safe=flags[:,:3].any(1)
    ok=flags[:,3]
    clean=ok&~safe
    assert torch.equal(rew,-(done&~clean).float())
    assert rew.unique().tolist()==[-1.,0.]
    assert not rew[(~safe)&ok&flags[:,4]].any()
    assert (rew[safe&ok]==-1.).all()
    assert (rew[flags[:,4]&~ok&~safe]==-1.).all()
    env=Obj(device='cpu',unwrapped=raw,max_episode_length=350)
    log=Ledger(env,Obj(gamma=1.))
    fault=torch.zeros_like(done)
    log.record((None,rew,done,{}),safe,ok,fault)
    log.report(1)
    assert log.counts[6]==-rew.sum() and log.counts[4]==128
    for bad,extra in [(rew,{'time_outs':flags[:,4]}),(torch.zeros_like(rew),{})]:
        try:
            log.record((None,bad,done,extra),safe,ok,fault)
        except (RuntimeError,ValueError):
            pass
        else:
            raise AssertionError('invalid learner reward accepted')


def migration():
    torch.manual_seed(13)
    actor=nn.Linear(2,1)
    net=nn.Sequential(nn.Linear(2,3),nn.SiLU(),nn.Linear(3,1))
    critic=nn.Module()
    critic.mlp=net
    critic.is_recurrent=False
    opt=torch.optim.Adam([*critic.parameters(),*actor.parameters()],lr=.1)
    x=torch.randn(32,2)
    (actor(x)+net(x)).square().mean().backward()
    opt.step()
    original=actor(x).detach()
    features=net[:-1](x).detach()
    state={p:{k:v.clone() for k,v in opt.state[p].items()} for p in actor.parameters()}
    assert net(x).abs().max()>0
    initialize(Obj(actor=actor,critic=critic,optimizer=opt,gamma=1.,lam=.9),66)
    assert torch.equal(actor(x),original) and torch.equal(net[:-1](x),features)
    assert not net(x).any() and not any(p in opt.state for p in net.parameters())
    assert all(torch.equal(opt.state[p][k],v) for p,s in state.items() for k,v in s.items())
    opt.zero_grad()
    net(x).sum().backward()
    opt.step()
    assert net(x).abs().max()>0


if __name__=='__main__':
    test()
    migration()
    print('PASS')

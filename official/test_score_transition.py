"""Exercise the actual score-fork and return hooks together on a CPU toy environment."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch

import torch

import clone_state
import commit_guard
import search_trial
import weighted_ppo
from advantage_check import check as check_advantages
from score_report import verify
from score_prefix import restore,measure_rank,summary
from score_returns import ScoreReturns
from blend_starts import BlendStarts,bound,BLENDS
from state_risk import load
from test_branch_transition import Toy,Learner,build_clone


@torch.inference_mode()
def run(folder,method="score"):
    n=210
    blended=method in BLENDS
    ticks=4096 if blended else 96
    rng=torch.Generator().manual_seed(866)
    env=Toy(folder,n)
    acc=env.acc
    def concentrated(x):
        score=150*(x[:,0]-.988)
        return torch.stack((torch.zeros_like(score),score,torch.zeros_like(score)),1)
    acc.split_net=concentrated
    target=acc.target_training
    target.combined=False
    target.draw.ratio.fill_(1.)
    env.max_episode_length=8
    env.get_observations=env.obs
    slots=acc.sampled_slots
    if blended:
        def reset(*,env_ids,state_ids):
            slots[env_ids]=state_ids[env_ids]
            return slots
        acc._sampler.reset=reset
        target.draw=BlendStarts(acc.state_cell_indices,66+760000,method)
        target.draw.attach(acc)
        acc._sampler.reset(env_ids=torch.arange(n))
        target.first=slots.clone()
        acc.sampled_cells.copy_(acc.state_cell_indices[slots])
        acc._sampler.state_ids.torch.copy_(slots)
        env.state.copy_(slots.float()/n)
    draws=slots.bincount(minlength=n)
    terms={}
    ledger={}
    def save(tick):
        assert tick==ticks
        ledger.update(ticks=tick,first=target.first,draws=draws.clone(),slots=target.slots.data())
        if blended:
            ledger.update(p=target.draw.p,q=target.draw.q,draw_summary=target.draw.audit())
    target.save=save
    env.termination_manager.get_term=lambda name:terms.get(name,env.dead)
    physical=env.step

    def step(actions):
        physical(actions)
        age=env.episode_length_buf
        done=(torch.rand(n,generator=rng)<.25)|(age==env.max_episode_length)
        bad=done&(torch.rand(n,generator=rng)<.16)
        terms['abnormal']=bad
        terms['success']=done&~bad
        rewards=terms['success'].float()-.01*actions[:,0].abs()
        age[done]=0
        if blended:
            # Deliberately reverse the physical lane order on every draw.
            acc._sampler.reset(env_ids=torch.where(done)[0].flip(0))
            new=slots[done].clone()
        else:
            new=torch.randint(n,(int(done.sum()),),generator=rng)
        slots[done]=new
        acc.sampled_cells[done]=acc.state_cell_indices[new]
        acc._sampler.state_ids.torch[done]=new
        env.state[done]=new.float()/n
        draws.add_(new.bincount(minlength=n))
        return env.obs(),rewards,done,{}

    env.step=step
    obs=env.obs()
    agent=Learner(obs)
    agent.learning_rate=.001
    st=agent.storage
    runner=Obj(env=env,alg=agent,is_distributed=True,
               save=lambda path,infos:Path(path).write_text('toy'))
    trial=Obj(name=method,stem='test',updates=ticks//32,seeds=(66,67))
    original_returns=agent.compute_returns
    reference=[]
    pool=ScoreReturns(agent)
    agent.compute_returns=pool.compute
    log=Obj(trial=trial,pool=pool,record=lambda actions:None,flush=lambda tick:None)
    def noop(*args,**kw):
        pass
    dist=Obj(is_initialized=lambda:True,get_rank=lambda:0,get_world_size=lambda:1,
             all_reduce=noop,ReduceOp=Obj(SUM='sum',MIN='min'),broadcast=noop,barrier=noop)
    config=dict(NIST_SEARCH=method,NIST_REWARD='five-official',NIST_LIGHT='1',NIST_RISK_MODE='tree',
                NIST_PPO_REDUCTION='loss',NIST_TARGET_DIR=str(folder),NIST_SPLIT_AUDIT=str(folder/'tree'))
    def write(raw,state,dst,*args):
        raw.state[dst]=state
    def consume(a):
        # The mock consumes every real minibatch with its loss weights but makes no optimizer step.
        assert a is agent and st.step==32
        u=0
        for b in st.mini_batch_generator(4,5):
            assert (b.loss_weight>0).all() and torch.isfinite(b.advantages).all()
            u+=len(b.loss_weight)
        assert u==n*32*5
        st.clear()
    clone=build_clone(env)
    expected=torch.Generator().manual_seed(335)
    with patch.object(torch.distributed,'get_world_size',lambda:1), \
         patch.object(torch.distributed,'all_reduce',noop), \
         patch.dict(os.environ,config,clear=True),patch.object(commit_guard,'dist',dist), \
         patch.object(clone_state,'Clone',return_value=clone), \
         patch.object(clone_state,'get_reset_state',lambda raw,src,*a:raw.state[src].clone()), \
         patch.object(clone_state,'set_reset_state',write), \
         patch.object(search_trial,'Diagnostics',return_value=log),patch.object(weighted_ppo,'update',consume):
        finish=commit_guard.install(runner,0.)
        for t in range(ticks):
            j=t%32
            # A fresh reset may be overwritten, but its preceding terminal must be untouched.
            prior_reward=st.rewards[:j].clone()
            prior_done=st.dones[:j].clone()
            action=agent.act(obs)
            assert torch.equal(st.rewards[:j],prior_reward) and torch.equal(st.dones[:j],prior_done)
            mean=obs['policy'][:,:8]+obs['perception'][:,:8]
            torch.testing.assert_close(action,mean+(mean.sigmoid()+.25)*torch.randn(mean.shape,generator=expected),
                                       rtol=0,atol=0)
            before=obs.clone()
            obs,reward,done,extras=env.step(action)
            agent.process_env_step(obs,reward,done,extras)
            for key in before.keys():
                assert torch.equal(st.observations[key][j],before[key])
            if j==31:
                original_returns(obs)
                reference.append((st.returns-st.values)[...,0].clone())
                agent.compute_returns(obs)
                assert not pool.edges and torch.isfinite(st.advantages).all()
                agent.update()
        runner.save(folder/'final.pt')
        finish()
    assert (folder/'final.pt').read_text()=='toy'
    tree=load(folder/'tree-0.pt')
    cover=load(folder/'coverage-tree-66.pt')
    a=load(folder/'advantages-66.pt')
    stats=check_advantages(a['data'],cover['rows'],max_weight=bound(method) if blended else 2.)
    meta,_,rows=verify(0,ledger,tree,cover,n,method)
    assert tree['method']==method
    if method=='score':
        assert tree['rows'][:,6].unique(sorted=True).tolist()==list(range(2,9))
    else:
        assert 2<=meta['max_fan']<=8
        try:
            verify(0,ledger,tree,cover,n,'score')
        except AssertionError:
            pass
        else:
            raise AssertionError('arm mismatch')
    assert meta['repeated']>0 and meta['boundary_copies']>0
    assert pool.summary(ticks//32)[:2]==[meta['events']-int((tree['rows'][:,0]%32==0).sum()),meta['prefix_copies']]
    assert len(rows)>0 and len(stats['shift'])==ticks//32
    if blended:
        assert [w['first'] for w in meta['history']]==[0,1950,3550]
        assert meta['history'][1]['min_ratio']<1<meta['history'][1]['max_ratio']
        # Check every sample, not only terminal rows, against the recorded lineage.
        from blend_report import verify_steps
        verify_steps(ledger,tree,a['data'],n,method)
        print('BLEND_TEST',method,meta['history'])
    # Compare the offline recursion with installed RSL-RL GAE on the exact same
    # observations, rewards, terminal flags and critic. No averaging in that path.
    raw=a['data'][:,0].double().numpy()
    events=tree['rows'][:,:-1].long().numpy()
    shift,mask,diffs=restore(raw,events,tree['discarded'].numpy(),tree['ends'].numpy(),
                             0,agent.gamma*agent.lam)
    ref=torch.stack(reference).double()
    err=float((ref-torch.from_numpy(raw+shift)).abs().max())
    assert err<2.e-6 and mask.any() and abs(shift).max()>1.e-3
    assert len(diffs)==pool.count and abs(abs(diffs).sum()-float(pool.change))<pool.count*1.e-6
    num,roots=measure_rank(a['data'],tree,agent.gamma*agent.lam,block=1)
    assert summary([num])['events']==pool.count and num['prefixes']==mask.sum()
    assert roots['branched']['mixed']>0 and roots['branched']['censored']>0
    print('SCORE_PREFIX_DIRECT_OK',err,mask.sum(),num['events'],roots['branched'])
    print('SCORE_TRANSITION_OK',meta['events'],meta['copies'],meta['boundary_copies'],meta['max_path'])


if __name__=='__main__':
    torch.manual_seed(49)
    torch.set_num_threads(1)
    for method in search_trial.SCORED:
        if method in BLENDS:
            continue
        torch.manual_seed(49)
        with TemporaryDirectory() as folder:
            run(Path(folder),method)

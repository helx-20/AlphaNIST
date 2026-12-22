"""Test the first PPO transition after copying, using CPU storage and toy physics."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch
import torch
from tensordict import TensorDict
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
import clone_state
import commit_guard
import search_trial
from light_split import TUNED,LightAudit,schedule
from temporal_rank import TIMED,AHEAD,validate as verify_temporal
from fork_returns import ForkReturns
from protected_pool import PROTECTED, RETAINED, validate as verify_protected
from survival_returns import SurvivorReturns, check as verify_survivors
from guard import limits
from tree_slots import SlotAudit


class Critic:
    is_recurrent=False

    def get_hidden_state(self):
        return None

    def reset(self,*args,**kwargs):
        pass

    def __call__(self,obs):
        return (obs['policy'][:,:1]+obs['extra_critic'][:,:1]*.3)


class Actor(Critic):
    """Independent per-lane Gaussian draws with an analytically checkable mean."""
    def __init__(self):
        self.gen=torch.Generator().manual_seed(335)

    def __call__(self,obs,stochastic_output):
        assert stochastic_output
        mean=obs['policy'][:,:8]+obs['perception'][:,:8]
        std=mean.sigmoid()+.25
        self.dist=torch.distributions.Normal(mean,std)
        self.output_distribution_params=(mean,std)
        return mean+std*torch.randn(mean.shape,generator=self.gen)

    def get_output_log_prob(self,x):
        return self.dist.log_prob(x).sum(-1)


class Learner(PPO):
    """Inherit installed act, process_env_step and compute_returns unchanged."""
    def __init__(self,obs):
        self.storage=RolloutStorage('rl',len(obs),32,obs,(8,))
        self.transition=RolloutStorage.Transition()
        self.actor,self.critic=Actor(),Critic()
        self.rnd=self.symmetry=None
        self.normalize_advantage_per_mini_batch=self.use_mixed_precision=False
        self.num_learning_epochs,self.num_mini_batches=5,4
        self.use_clipped_value_loss=True
        self.schedule,self.desired_kl='adaptive',.01
        self.gamma,self.lam=.99,.95


class Scene(dict):
    def write_data_to_sim(self):
        pass


class Toy:
    """Exercise the installed training hooks without starting a simulator or DDP."""
    def __init__(self,folder,n=500):
        self.num_envs=n
        ids=torch.arange(n)
        self.device='cpu'
        self.clip_actions=None
        self.cfg=Obj(seed=66)
        self.episode_length_buf=torch.zeros(n,dtype=torch.long)
        self.unwrapped=self
        self.state=ids.float()/n
        self.dead=torch.zeros(n,dtype=torch.bool)
        self.termination_manager=Obj(get_term=lambda _:self.dead,
                                    get_term_cfg=lambda _:Obj(func=Obj(_joint_ids=list(range(7)))))
        vel=limits('cpu',1.).expand(n,-1)
        arm=Obj(actuator_velocity_limit=vel,damping=1.,stiffness=1.)
        self.scene=Scene(robot=Obj(actuators={'panda_arm':arm},
                                   data=Obj(soft_joint_vel_limits=Obj(torch=vel))))
        self.sim=Obj(forward=lambda:None)
        joint=Obj(_joint_names=[f'panda_joint{i}' for i in range(1,8)],_scale=1.)
        self.action_manager=Obj(get_term=lambda _:joint,action=torch.zeros(n,8),prev_action=torch.zeros(n,8))
        self.history=Obj(_stack_dim_internal=None,_num_pushes=ids.clone(),_buffer=ids[None,:].clone())
        self.observation_manager=Obj(_group_obs_term_history_buffer={'group':{'p':self.history}})
        cells=ids%35
        def scores(x):
            return torch.stack((torch.zeros(n),x[:,0],torch.zeros(n)),1)
        ratios=torch.where(ids%3==1,.5,1.125)
        target=Obj(folder=folder,combined=True,mode='tree',draw=Obj(ratio=ratios),
                   slots=SlotAudit(cells,range(7)),first=ids.clone())
        self.acc=Obj(sampled_slots=ids.clone(),sampled_cells=cells.clone(),state_cell_indices=cells,
                     _sampler=Obj(state_ids=Obj(torch=ids.clone())),episode_ratio=torch.ones(n),
                     target_training=target,recursive_split=True,split_net=scores,reset_assets=[])
        self.event_manager=Obj(get_term_cfg=lambda _:Obj(func=self.acc))

    def obs(self):
        x=self.state[:,None]
        return TensorDict(dict(policy=x.expand(-1,150).clone(),
                               perception=(x*.125).expand(-1,2304).clone(),
                               extra_critic=(x+1.).expand(-1,17).clone()),batch_size=[len(x)])

    def step(self,actions):
        self.action_manager.prev_action.copy_(self.action_manager.action)
        self.action_manager.action.copy_(actions)
        self.state+=.001*actions[:,0]
        self.episode_length_buf+=1
        return self.obs(),torch.full_like(self.state,.25),self.dead,{}


def build_clone(env):
    obj=clone_state.Clone.__new__(clone_state.Clone)
    obj.debug=False
    obj.raw=env
    obj.acc=env.acc
    obj.mu=env.state.clone()
    obj.warm=env.state.clone()
    obj.friction=env.state.clone()
    obj.orig_mu=obj.mu.clone()
    obj.orig_friction=obj.friction.clone()
    return obj


@torch.inference_mode()
def run(folder,mode,*,light=False,method=None):
    period,quota=schedule(method)
    env=Toy(folder,n=2000 if light else 500)
    if light:
        env.acc.target_training.combined=False
        env.acc.target_training.draw.ratio.fill_(1.)
    obs=env.obs()
    agent=Learner(obs)
    storage=agent.storage
    if method:
        if method in RETAINED:
            agent.gamma,agent.lam=.995,.9
            pool=SurvivorReturns(agent,period)
        else:
            pool=ForkReturns(agent,period)
        agent.compute_returns=pool.compute
        diagnostics=Obj(trial=Obj(name=method),pool=pool,record=lambda *args:None)
    else:
        diagnostics=None
    runner=Obj(env=env,alg=agent,is_distributed=True,save=None)
    clone=build_clone(env)
    config=dict(NIST_REWARD='five-official',NIST_COMBINED='0' if light else '1',NIST_HALF='0',
                NIST_LIGHT='1' if light else '0',
                NIST_RISK_MODE='tree',NIST_PPO_REDUCTION=mode,NIST_TARGET_DIR=str(folder),
                NIST_SPLIT_AUDIT=str(folder/'tree'))
    dist=Obj(is_initialized=lambda:True,get_rank=lambda:0,get_world_size=lambda:1,all_reduce=lambda *a,**kw:None)
    def write(raw,state,dst,*args):
        raw.state[dst]=state
    if method:
        config['NIST_SEARCH']=method
    audits=[]
    def prepare_audit(*args,**kwargs):
        audits.append(LightAudit(*args,**kwargs))
        return audits[-1]
    if method in RETAINED or method in PROTECTED:
        config['NIST_SPLIT_AUDIT']=str(folder/method)
    if method in TIMED:
        config['NIST_BRANCH_CAUSE']=str(folder/'StableEqual20.pt')
        config['NIST_SPLIT_AUDIT']=str(folder/method)
    expected_rng=torch.Generator().manual_seed(335)
    with patch('light_split.LightAudit',side_effect=prepare_audit), \
         patch.object(search_trial,'Diagnostics',return_value=diagnostics), \
         patch.dict(os.environ,config,clear=True),patch.object(commit_guard,'dist',dist), \
         patch.object(clone_state,'Clone',return_value=clone), \
         patch.object(clone_state,'get_reset_state',lambda raw,src,*a:raw.state[src].clone()), \
         patch.object(clone_state,'set_reset_state',write),patch.object(clone,'copy',wraps=clone.copy) as copied:
        commit_guard.install(runner,0.)
        counts=[]
        repeat=0
        for tick in range(33):
            j=tick%32
            old=obs.clone()
            w=env.acc.episode_ratio.clone()
            prev=env.action_manager.action.clone()
            hist=env.history._buffer.clone()
            before=copied.call_count
            actions=agent.act(obs)
            mask=torch.arange(env.num_envs)
            if tick and tick%period==0:
                assert copied.call_count==before+1
                src,dst,_=copied.call_args.args
                mask[dst]=src
                counts.append(len(dst))
                repeat+=int((w[src]<1).sum())
                assert not torch.equal(old['policy'][dst],old['policy'][src])
                assert torch.equal(env.action_manager.action,prev[mask])
                assert torch.equal(env.history._buffer,hist[:,mask])
                assert torch.equal(env.state,old['policy'][mask,0])
                if j:
                    assert storage.dones[j-1].sum()==len(dst)
                    assert storage.dones[j-1,dst].all()
                    torch.testing.assert_close(storage.rewards[j-1,dst],.25+agent.gamma*agent.critic(old)[dst])
                else:
                    assert not storage.dones[-1].any() and (storage.rewards[-1]==.25).all()
            else:
                assert copied.call_count==before
            if light:
                w2=env.acc.episode_ratio
                assert int((w2*12).round().sum())==12*env.num_envs
                if tick>=period:
                    assert (w2==4/3).any() and (w2<=.5).any()
                    if not method:
                        assert (w2==.25).any()
            expected=old[mask]
            mean=expected['policy'][:,:8]+expected['perception'][:,:8]
            std=mean.sigmoid()+.25
            chosen=mean+std*torch.randn(mean.shape,generator=expected_rng)
            torch.testing.assert_close(actions,chosen,rtol=0,atol=0)
            obs,reward,done,extras=runner.env.step(actions)
            agent.process_env_step(obs,reward,done,extras)
            for key in expected.keys():
                assert torch.equal(storage.observations[key][j],expected[key])
            assert torch.equal(storage.actions[j],chosen)
            torch.testing.assert_close(storage.values[j],agent.critic(expected))
            logp=torch.distributions.Normal(mean,std).log_prob(chosen).sum(-1)
            torch.testing.assert_close(storage.actions_log_prob[j,:,0],logp)
            for x,y in zip(storage.distribution_params,(mean,std),strict=True):
                assert torch.equal(x[j],y)
            if tick==31:
                agent.compute_returns(obs)
                torch.testing.assert_close(storage.returns[-1],.25+agent.gamma*agent.critic(obs))
                # Consume this rollout without an optimizer step, then cross the boundary.
                for _ in storage.mini_batch_generator(4,5):
                    pass
                storage.clear()
        assert len(counts)==32//period and min(counts)>0 and repeat>0
        if method:
            assert pool.summary(1)[1]==sum(counts[:-1])
        if method in PROTECTED or method in RETAINED:
            audit,=audits
            audit.save(33,0)
            data=torch.load(folder/f'{method}-0.pt',weights_only=True)
            assert 'temporal' not in data
            if method in PROTECTED:
                info=verify_protected(method,data['rows'].numpy(),data['protection'],data['dropped'].numpy())
                assert sum(x['drawn']['n'] for x in info['by_task'])==sum(counts)
        if method in RETAINED:
            stats=verify_survivors(data['retained'],data['rows'].numpy(),env.num_envs,1)
            assert stats['draws']==sum(counts[:-1])
            assert stats['changed']==stats['prefixes']>0
        if method in TIMED:
            audit,=audits
            audit.save(33,0)
            data=torch.load(folder/f'{method}-0.pt',weights_only=True)
            check=verify_temporal(method,data['rows'].numpy(),data['temporal'])
            assert check['low']['frames']==sum(counts)*4
            assert check['high']['frames']==len(data['rows'])
            assert data['quota']==50 and data['period']==8
            assert (data['temporal']['high'][:,0]!=data['rows'][:,6]).any()
        print(mode,counts,'from earlier splits',repeat)
        return counts,repeat


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        assert run(root,'loss')==run(root,'draw')
        copies,_=run(root,'loss',light=True)
        assert copies[0]==30
        for method,(period,quota) in TUNED.items():
            if method in TIMED:
                # The real checkpoint is tested separately in test_temporal_rank.
                fake=torch.nn.Linear(294,2,bias=False)
                with torch.no_grad():
                    fake.weight.zero_()
                    fake.weight[1,0]=2.
                with patch('temporal_rank.digest',return_value=AHEAD), \
                     patch('safety_timing.network',return_value=fake) as restore:
                    copies,_=run(root,'loss',light=True,method=method)
                    restore.assert_called_once_with(root/'StableAhead8.pt',device='cpu')
            else:
                copies,_=run(root,'loss',light=True,method=method)
            assert copies[0]==5*(400//quota+2*(400//(quota*4)))
    print('PASS')

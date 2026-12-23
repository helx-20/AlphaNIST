"""Exercise delayed reset probabilities through the installed rollout and PPO hooks."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
from unittest.mock import patch

import torch

import commit_guard
import search_trial
import weighted_ppo
from rms_starts import RmsStarts
from online_starts import OnlineStarts
from online_report import verify
from test_branch_transition import Toy,Learner


@torch.inference_mode()
def run(folder,method='history'):
    n=35
    # The back-loaded schedule first changes its reset law on refresh two.
    ticks=4096 if method=='bandback' else 2048
    ids=torch.arange(n)
    env=Toy(folder,n)
    acc=env.acc
    target=acc.target_training
    target.mode='control'
    target.combined=False
    del acc.split_net
    acc.recursive_split=False
    from risk_bands import BANDS,groups
    info=None
    if method in BANDS:
        cells=acc.state_cell_indices
        logits=torch.arange(len(cells)*3,dtype=torch.float32).reshape(-1,3).sin()
        probs=logits.softmax(-1)
        info=dict(probabilities=probs,groups=groups(cells,probs,method))
    target.draw=sampler=(RmsStarts(acc.state_cell_indices,760066) if method=='rms' else
                         OnlineStarts(acc.state_cell_indices,760066,method,info))

    def reset(*,env_ids,state_ids):
        acc.sampled_slots[env_ids]=state_ids[env_ids]
        acc.sampled_cells[env_ids]=acc.state_cell_indices[state_ids[env_ids]]
        return acc.sampled_slots

    acc._sampler.reset=reset
    sampler.attach(acc)
    target.first=acc._sampler.reset(env_ids=ids).clone()
    events={}
    env.termination_manager.get_term=lambda name:events.get(name,env.dead)
    obs=env.obs()

    def action(a):
        age=env.episode_length_buf
        age+=1
        done=age==torch.where(ids==0,350,11+ids)
        bad=(acc.sampled_slots%4==0)&done
        events['abnormal']=bad
        events['success']=done&~bad&(age<350)
        env.episode_length_buf[done]=0
        acc._sampler.reset(env_ids=torch.where(done)[0])
        return obs,torch.zeros(n),done,{}

    env.step=action
    agent=Learner(obs)
    st=agent.storage
    st.distribution_params=(torch.zeros_like(st.actions),torch.ones_like(st.actions))
    runner=Obj(env=env,alg=agent,is_distributed=True,save=None)
    agent.learning_rate=.001
    dist=Obj(is_initialized=lambda:True,get_rank=lambda:0,get_world_size=lambda:1,
             all_reduce=lambda *a,**k:None,ReduceOp=Obj(SUM=0,MIN=1))
    log=Obj(trial=search_trial.Trial(method,66,1000),record=lambda actions:None,flush=lambda tick:None)
    raw=[]
    def consume(agent):
        weights=st.actions[:,:,0].double()
        scale=weights.numel()/weights.sum()
        count=0
        for batch in st.mini_batch_generator(4,5):
            expected=(batch.actions[:,0].double()*scale).float()
            assert torch.equal(batch.loss_weight,expected)
            count+=len(batch.actions)
        assert count==n*32*5
        st.clear()
    config=dict(NIST_REWARD='five-official',NIST_LIGHT='1',NIST_RISK_MODE='control',
                NIST_PPO_REDUCTION='loss',NIST_TARGET_DIR=str(folder),NIST_SEARCH=method)
    with patch.dict(os.environ,config,clear=True),patch.object(commit_guard,'dist',dist), \
         patch.object(search_trial,'Diagnostics',return_value=log),patch.object(weighted_ppo,'update',consume):
        commit_guard.install(runner,0.)
        draws=st.mini_batch_generator.__self__
        for t in range(ticks):
            w=acc.episode_ratio.clone()
            st.actions[t%32,:,0]=w
            st.returns[t%32,:,0]=(acc.sampled_slots.float()+1.).square()*(t%3-1)
            env.step(torch.zeros(n,8))
            assert torch.equal(w,draws.weights[t%32])
            if t%32==31:
                st.step=32
                st.values.zero_()
                raw.append(torch.stack((st.returns[...,0],st.advantages[...,0],draws.weights)))
                agent.update()
        assert bool((acc.episode_ratio==1).all())==(method=='strata')
        draws.coverage.save(ticks)
        data=torch.load(draws.coverage.path,map_location='cpu',weights_only=True)
        ledger=dict(seed=66,ticks=ticks,first=target.first,slots=target.slots.data(),draws=sampler.counts,
                    draw_summary=sampler.audit(),p=sampler.p,q=sampler.q)
        versions,rows=verify(0,ledger,data,n,torch.stack(raw) if method=='rms' else None,method=method)
        assert len(versions)==(3 if method=='bandback' else 2) and len(rows)>0 and versions[-1]['failed']>0
        if method=='bandback':
            assert versions[1]['mix']==0. and versions[1]['max_ratio']==1.
            assert versions[2]['mix']>0 and versions[2]['max_ratio']>1.
        if method=='strata':
            assert (rows[:,4:6]==1).all()
        else:
            assert (rows[:,4]!=1).any() and (rows[:,5]!=1).any()
        print('ONLINE_TRANSITION_OK',method,len(rows),versions[-1]['failed'])


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        run(Path(folder))
    with TemporaryDirectory() as folder:
        run(Path(folder),'rms')

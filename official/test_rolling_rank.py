"""Paired rank checks including ties, incomplete tails and foil controls."""
from types import SimpleNamespace as Obj
import numpy as np
import torch
from rolling_rank import catalog_scores,collect,SCORES
from rolling_rank_report import report,request
from tree_split import plan


def test():
    n=640
    ids=torch.arange(n)
    cells=ids%5
    z=torch.zeros(n)
    monitor=Obj(success_size=z.clone(),success_rate=z.clone(),success_pointer=z.clone(),_outcome_buf=z.clone())
    def assign(*,env_ids,state_ids):
        acc.sampled_slots[env_ids]=state_ids[env_ids]
        acc.sampled_cells[env_ids]=cells[state_ids[env_ids]]
        return acc.sampled_slots
    sampler=Obj(reset=assign,reseed=lambda seed:None,episode_counts=Obj(torch=z.clone()))
    acc=Obj(_sampler=sampler,success_monitor=monitor,monitor_success_rate=monitor.success_rate,
            sampled_slots=ids.clone(),state_cell_indices=cells,sampled_cells=cells.clone(),state_tag_names=['test'])
    age=torch.zeros_like(ids)
    obs={'perception':torch.zeros(1).expand(n,2304),'policy':torch.zeros(n,1)}
    def reset():
        sampler.reset(env_ids=ids)
        age.zero_()
        obs['policy'].zero_()
        return obs,{}
    def copy(s,d,o):
        age[d]=age[s]
        acc.sampled_slots[d]=acc.sampled_slots[s]
        acc.sampled_cells[d]=acc.sampled_cells[s]
        o['policy'][d]=o['policy'][s]
    env=Obj(num_envs=n,device='cpu',reset=reset)
    clone=Obj(env=env,lanes=ids,acc=acc,raw=Obj(episode_length_buf=age),
              orig_mu=z,mu=z,orig_friction=z,friction=z,restore=lambda _:None,copy=copy)
    def actor(obs,**kw):
        return torch.rand(n,8)
    def net(x):
        return torch.cat((z[:,None],x[:,:1]),1)
    def step(env,a):
        age.add_(1)
        done=(a[:,0]<.024)|(age>=65)
        fail=done & (a[:,1]<.1)
        flags=torch.zeros((n,6),dtype=torch.bool)
        flags[:,2]=fail & (age<65)
        flags[:,5]=age>=65
        flags[:,4]=done & ~fail
        age[done]=0
        sampler.reset(env_ids=ids[done])
        obs['policy'][:,0].copy_(a[:,1])
        return obs,done,flags

    seed=512500
    k=1024
    nets={name:net for name in SCORES}
    cfg=dict(per_task=k,n=n,horizon=65,draw_seed=seed+27000)
    d=collect(clone,actor,nets,step,lambda:None,seed,65,k)
    res=report(dict(cfg=cfg,**d))
    assert res['starts']==5*k and res['safety']>0 and res['timeout']>0
    assert res['arms']['binary']==res['arms']['equal']==res['arms']['safety']
    assert res['arms']['binary'][1]['eligible_safety']==res['safety']-res['first_action_safety']
    assert res['paired'][32]['equal_minus_safety']['interval_pp']==[0.,0.]
    d['rows'][1,0,2]+=1
    try:
        report(dict(cfg=cfg,**d))
    except AssertionError:
        pass
    else:
        raise AssertionError('inconsistent ages accepted')


def test_catalog():
    n=14
    num=51
    cells=torch.arange(num)%5
    ids=torch.arange(n)
    initial=ids.flip(0).clone()
    def assign(state_ids):
        acc.sampled_slots.copy_(state_ids)
    sampler=Obj(reset=assign)
    acc=Obj(sampled_slots=initial.clone(),monitor_success_rate=torch.zeros(num),
            state_cell_indices=cells,_sampler=sampler)
    def observations():
        return dict(policy=acc.sampled_slots.float()[:,None]/num,
                    perception=torch.zeros(n,2304))
    env=Obj(num_envs=n,device='cpu',reset=lambda:sampler.reset(),
            get_observations=observations)
    def net(x):
        return torch.cat((torch.zeros_like(x[:,:1]),x[:,:1]),1)
    def alt(x):
        return net(-x)
    scores=catalog_scores(env,acc,dict(binary=net,safety=alt,equal=alt))
    assert torch.equal(acc.sampled_slots,initial) and sampler.reset is assign
    assert torch.equal(scores['high']['safety'],scores['high']['equal'])
    assert torch.equal(torch.where(scores['high']['binary']>0)[0],torch.arange(num-5,num))
    assert torch.equal(torch.where(scores['high']['equal']>0)[0],torch.arange(5))
    assert torch.allclose(scores['scores']['binary'],torch.sigmoid(torch.arange(num)/num))


def test_rank():
    gen=torch.Generator().manual_seed(789)
    for n in (12,200,2560):
        for _ in range(8):
            task=torch.randint(0,5,(n,),generator=gen)
            ages=torch.randint(0,5,(n,),generator=gen)
            scores=torch.randint(0,8,(n,),generator=gen).float()/8
            p=plan(task,ages,torch.ones_like(scores),scores,gen)
            expected=torch.zeros_like(task)
            expected[p.src]=p.fan-1
            x=request(scores.numpy(),task.numpy(),ages.numpy()>0)
            assert np.array_equal(x,expected.numpy())


if __name__=='__main__':
    torch.set_num_threads(1)
    test_catalog()
    test_rank()
    test()
    print('PASS')

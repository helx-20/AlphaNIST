"""One frozen, pre-action fork at age 8, 16, 24, or 32 with full first-episode gradient credit."""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from cycle_rule import FULL,REF,POP,mask,TIMES
from cycle_rollout import begin,summarize,add_paths,DIM,STEPS
from cycle_expand import denominator
from early_choice import AGES,RULES,FLAGS,PRICE,select,columns,copy_history,gae_check,Endpoints
from early_metric import combined
from fork_head import load_frozen,forecast,merit
from freeze_rollout import make_score
from single_cost import SignedProbe
from state_risk import digest
from target_training import fingerprint


def nominate(alg,copier,obs,net,head,order,eligible,origin,task,at):
    """Use only the policy input, critic value, current age and proposal weight."""
    cloud=obs['perception'].reshape(FULL,768,3)[:,::16].flatten(1)
    x=torch.cat((obs['policy'],cloud),1)
    assert x.shape==(FULL,294)
    probs=net(x).softmax(1)
    assert probs.shape==(FULL,3)
    total=probs[:,1:].sum(1).clamp(0.,1.)
    val=alg.critic(obs).flatten()
    assert not alg.critic.is_recurrent and torch.isfinite(val).all()
    pred=forecast(head,x,val,order.new_full(order.shape,at))
    grid=columns(origin,total,pred)
    assert torch.allclose(grid[:,0],merit(pred,origin),rtol=1.e-14,atol=0)
    choice=select(order,eligible,grid,pred[:,1])
    src,dst=choice.source,choice.destination
    slot=copier.acc.sampled_slots.clone()
    panel={k:y.cpu().clone() for k,y in dict(x=x,v=val,prob=probs,p=total,slot=slot,task=task,
                active=eligible,origin=origin,order=order,pred=pred,grid=grid).items()}
    receipt=dict(x=x[src].cpu(),age=at,src=src.cpu(),dst=dst.cpu(),
                 key=slot[src].cpu(),val=val[src].cpu(),p=total[src].cpu(),panel=panel)
    if len(src):
        copier.copy(src,dst,obs)
    return choice,receipt


def credit(alg,st,b,at,adv,mass,src,dst,receipt,audit):
    """Obtain P from the common prefix with weights equal to the unnormalized advantage difference."""
    assert at==b or (b==0 and at<32)
    loc=at-b
    both=torch.stack((src,dst),1)
    receipt.update(adv=adv[loc,both].cpu(),actions=st.actions[loc,both].cpu(),
                   dist=[z[loc,both].cpu() for z in st.distribution_params])
    for z in receipt['dist']:
        assert torch.allclose(z[:,0],z[:,1],rtol=0.,atol=1.e-5)
    receipt['gae_gap']=gae_check(adv,at,src,dst)
    v=adv.new_zeros((len(src),DIM))
    if loc:
        raw=torch.zeros_like(adv)
        raw[:loc,src]=adv[:loc,src]-adv[:loc,dst]
        add_paths(alg.actor,st,src,raw,v)
        if audit and len(src):
            # Independent prefix-only gradients in the two corresponding lanes.
            du=adv.new_zeros((len(both)*2,DIM))
            h=torch.zeros_like(adv)
            h[:loc]=mass[:loc]
            add_paths(alg.actor,st,both.flatten(),h,du)
            delta=du[::2]-du[1::2]
            u=du.norm().clamp_min(1.e-5)
            gap=(delta-v).norm()/u
            receipt['prefix_gap']=float(gap)
            assert gap<.004,gap
    return v


@torch.no_grad()
def block(runner,copier,index,net,head,centers,scale,audit):
    from grow_source import random_stamp
    env=runner.env
    raw=env.unwrapped
    alg=runner.alg
    st=alg.storage
    draw=copier.acc.target_training.draw
    obs,order,origin,task,entry=begin(env,copier,index,dist.get_rank())
    dev=order.device
    assert alg.gamma==.995 and alg.lam==.9 and alg.entropy_coef==.006
    assert st.step==0 and not alg.rnd and not alg.actor.is_recurrent
    active=torch.ones(FULL,dtype=torch.bool,device=dev)
    duration=torch.zeros_like(order)
    faults=duration.new_zeros(())
    term=raw.termination_manager.get_term
    at=AGES[index%4]
    ref=order[:REF]
    ids=ref.clone()
    ref_end=torch.zeros((REF,len(FLAGS)),dtype=torch.bool,device=dev)
    tally=torch.zeros((REF,DIM),device=dev)
    evidence=[]
    endpoints=None
    for t in range(0,STEPS,32):
        torch._assert_async((raw.episode_length_buf[active]==t).all(),'wrong eligibility')
        for step in range(t,t+32):
            if step==at:
                eligible=active.clone()
                if step>t:
                    eligible&=~st.dones[:step-t,:,0].bool().any(0)
                assert (raw.episode_length_buf[eligible]==at).all()
                prior=random_stamp(dev)
                choice,extra=nominate(alg,copier,obs,net,head,order,eligible,origin,task,at)
                src,dst=choice.source,choice.destination
                assert random_stamp(dev)==prior
                endpoints=Endpoints(src,dst)
                if t==at:
                    # A new 32-step rollout: shared earlier gradients cancel identically.
                    active[dst]=True
                    duration[dst]=t
                else:
                    assert t==0 and active.all() and (duration==0).all()
                ids=torch.cat((ref,src,dst))
                assert len(ids)==len(ids.unique())
                tally=torch.cat((tally,tally.new_zeros((2*len(src),DIM))))
                entry.update(order=fingerprint([order]),decision=prior)
            actions=alg.act(obs)
            draw.tick=step+1
            obs,reward,done,extras=env.step(actions)
            alg.process_env_step(obs,reward,done,extras)
            faults+=term('solver_fault').long().sum()
            if endpoints is not None:
                endpoints.step(term,done)
            flags=torch.stack([term(k) for k in FLAGS],dim=1)[ref].bool()
            live_ref=~ref_end.any(1)
            ended=done.flatten()[ref].bool()
            torch._assert_async((~live_ref|(flags.any(1)==ended)).all(),'reference flag mismatch')
            ref_end|=flags&(live_ref&ended)[:,None]
            copier.restore(done.bool().flatten())
        if t==0 and at<32:
            copy_history(st,at,src,dst)
        alg.compute_returns(obs)
        assert st.step==32
        adv=(st.returns-st.values).squeeze(-1)
        live,active=mask(active,st.dones[...,0].bool())
        duration+=live.long().sum(0)
        mass=adv*live
        if t<=at<t+32:
            prefix=credit(alg,st,t,at,adv,mass,src,dst,extra,audit)
        check=SignedProbe(st,entry['seed']+5+t) if audit else None
        add_paths(alg.actor,st,ids,mass,tally,check)
        if check is not None and check.n:
            evidence.append(dict(t=t,**check.check(alg.actor,st)))
        st.clear()
    assert faults.item()==0,('SOLVER_FAULT',faults.item())
    assert not active.any() and 1<=duration.min() and duration.max()<=350
    assert ref_end.any(1).all()
    entry.update(end=random_stamp(dev),drawn=draw.total,proof=evidence)
    entry.update(summarize(ref,src,dst,tally,origin,task,duration,choice,centers,at))
    extra.update(endpoints.close(at,duration))
    extra.update(ref_terminal=ref_end.cpu(),ref_time=duration[ref].cpu())
    entry['rules']=list(RULES)
    entry['price']=PRICE
    entry['credit']=combined(tally,prefix,ref,src,dst,duration,origin,centers,scale,at)
    return entry,extra


def measure(runner,trial):
    from pool_clone import MixedClone
    from weighted_ppo import validate
    from more_plan import START,TABLE
    from grow_source import check_law
    assert trial.name=='growplain' and dist.get_world_size()==2 and trial.first==74
    rank=dist.get_rank()
    alg=runner.alg
    validate(alg)
    assert runner.current_learning_iteration==72001 and runner.env.clip_actions is None
    alg.train_mode()
    copier=MixedClone(runner.env.unwrapped)
    target=copier.acc.target_training
    check_law(trial.name,target.draw.p,target.draw.q,target.draw.ratio)
    risk=target.proposal['risk']
    net,_=make_score(runner.env.device,target)
    path=Path(os.environ['NIST_TARGET_DIR'])
    method=os.environ['FROZEN_ARM']
    start=int(os.environ['FROZEN_BEGIN'])
    blocks=int(os.environ['FROZEN_COUNT'])
    assert method=='judge' and (start,blocks) in ((9900,4),(9000,128),(9128,128),(9256,128),(9384,128))
    head=load_frozen(os.environ['FORK_FILE'],os.environ['FORK_PIN'],runner.env.device)
    get_state=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=get_state()
    centers=tables=pin=None
    if method=='judge':
        src=Path(os.environ['CYCLE_FILE'])
        pin=os.environ['CYCLE_PIN']
        assert digest(src)==pin
        record=torch.load(src,map_location=runner.env.device,weights_only=True)
        assert digest(src)==pin and (record['actor'],record['table'],record['risk'],record['nets'])==(
                START,TABLE,risk,initial)
        centers,tables=record['centers'],record['tables']
        assert len(centers)==2 and tuple(tables)==TIMES
        assert all(t.shape==(DIM,) and t.dtype==torch.double and t.isfinite().all() for t in centers)
    if head is not None:
        assert (head['actor'],head['law'],head['risk'],head['nets'],head['pin'])==(
                START,TABLE,risk,initial,pin)
        assert tuple(head['model'])==tuple(net.state_dict())
        assert all(torch.equal(a,head['model'][k]) for k,a in net.state_dict().items())
    print('FROZEN_START',rank,START,TABLE,risk,initial,method,blocks,start,pin,flush=True)
    scale=denominator(os.environ['NIST_CONTINUE'],alg.actor,runner.env.device)
    for i in range(start,start+blocks):
        entry,extras=block(runner,copier,i,net,head,centers,scale,start==9900)
        if head is not None:
            entry['head']=os.environ['FORK_PIN']
        assert get_state()==initial
        entry.update(actor=START,table=TABLE,risk=risk,nets=initial,arm=method,calibration=pin)
        if extras is not None:
            pack=path/f'fit-{i}-{rank}.pt'
            with pack.open('xb') as f:
                torch.save(extras,f)
            entry['file']=digest(pack)
        with (path/f'block-{i}-{rank}.json').open('x') as f:
            json.dump(entry,f,sort_keys=True,allow_nan=False)
        print('FROZEN_BLOCK',rank,i,entry.get('counts',[]),entry.get('eligible'),len(entry.get('forks',[])),
              max((x['full_relative'] for x in entry['proof']),default=0),
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('FROZEN_END',rank,method,blocks,initial,flush=True)

"""Ordered decisions on a common first-episode spine. A different copy for each decision age."""
import json,os
from pathlib import Path
import torch
import torch.distributed as dist
from cycle_rule import centered,mask,TIMES
from cycle_rollout import begin,add_paths,DIM,STEPS
from cycle_expand import denominator,transformed,POLICY
from early_rollout import credit
from early_choice import copy_history,FLAGS
from sequence_schedule import FULL,REF,union_bound,Admission
from freeze_rollout import make_score
from fork_head import load_frozen,forecast,merit
from single_cost import SignedProbe
from state_risk import digest
from target_training import fingerprint


def decide(alg,copier,obs,head,admit,active,weight,age):
    cloud=obs['perception'].reshape(FULL,768,3)[:,::16].flatten(1)
    x=torch.cat((obs['policy'],cloud),1)
    assert x.shape==(FULL,294)
    value=alg.critic(obs).flatten()
    assert not alg.critic.is_recurrent and torch.isfinite(value).all()
    pred=forecast(head,x,value,admit.order.new_full((FULL,),age))
    score=merit(pred,weight)
    pick=admit.choose(age,active,score)
    s,d=pick.source,pick.destination
    receipt=dict(age=age,x=x.cpu().clone(),value=value.cpu(),forecast=pred.cpu(),scores=score.cpu(),use=pick.use.cpu(),src=s.cpu(),dst=d.cpu(),
                 available=list(pick.available),selected=list(pick.selected))
    if len(s):
        copier.copy(s,d,obs)
    return pick,receipt


def snapshot(st,local,s,d,diag):
    lanes=torch.stack([s,d],1)
    diag.update(actions=st.actions[local,lanes].cpu(),
                dist=[p[local,lanes].cpu() for p in st.distribution_params])
    assert len(diag['dist'])==2
    for x in diag['dist']:
        torch.testing.assert_close(x[:,0],x[:,1],rtol=0.,atol=1.e-5)


def reduce(y,src,dst,duration,w,centers,scale):
    assert y.shape==(len(src)*2,DIM)
    if len(src)==0:
        return torch.zeros(0,2,dtype=torch.float64)
    out=[]
    for a,s,d in zip(y.reshape(-1,2,DIM).split(12),src.split(12),dst.split(12),strict=True):
        diff=a[:,0]-a[:,1]
        dt=duration[s]-duration[d]
        raw=centered(diff,dt,w[s],*centers)
        adam=transformed(diff,dt,w[s],*centers,scale)
        out.append(torch.stack((raw,adam),1)/4.)
    return torch.cat(out).cpu()


def reference(tally,ref,duration,origin,centers,scale):
    y=tally[:len(ref)]
    raw=centered(y,duration[ref],origin[ref],*centers)
    adam=transformed(y,duration[ref],origin[ref],*centers,scale)
    assert torch.isfinite(raw).all() and torch.isfinite(adam).all()
    return dict(total=int(duration[ref].sum()),raw=raw.sum().item(),adam=adam.sum().item())

@torch.no_grad()
def block(runner,copier,index,net,head,centers,scale,audit,early):
    from grow_source import random_stamp
    env=runner.env
    raw=env.unwrapped
    alg=runner.alg
    st=alg.storage
    draw=copier.acc.target_training.draw
    obs,order,origin,task,entry=begin(env,copier,index,dist.get_rank())
    original=copier.acc.sampled_slots.clone()
    dev=order.device
    assert alg.gamma==.995 and alg.lam==.9 and alg.entropy_coef==.006
    assert st.step==0 and not alg.rnd and not alg.actor.is_recurrent
    active=torch.ones(FULL,dtype=torch.bool,device=dev)
    duration=torch.zeros_like(order)
    faults=duration.new_zeros(())
    term=raw.termination_manager.get_term
    admit=Admission(order,early)
    ref=order[:REF]
    ids=ref.clone()
    terminal=torch.zeros((FULL,len(FLAGS)),dtype=torch.bool,device=dev)
    # Two independent rows per (source, decision time), even if a source recurs later.
    tally=torch.zeros((REF+2*union_bound(early),DIM),device=dev)
    evidence=[]
    epochs=[]
    factor,key=scale
    assert key==POLICY
    for t in range(0,STEPS,32):
        torch._assert_async((raw.episode_length_buf[active]==t).all(),'wrong eligibility')
        rec=None
        for step in range(t,t+32):
            if step in admit.times:
                assert rec is None
                eligible=active.clone()
                if step>t:
                    eligible&=~st.dones[:step-t,:,0].bool().any(0)
                assert (raw.episode_length_buf[eligible]==step).all()
                prior=random_stamp(dev)
                pick,rec=decide(alg,copier,obs,head,admit,eligible,origin,step)
                s,d=pick.source,pick.destination
                assert random_stamp(dev)==prior
                assert torch.equal(copier.acc.sampled_slots[s],original[s])
                terminal[d]=False
                if step==t:
                    active[d]=True
                    duration[d]=t
                else:
                    assert t==0 and active.all() and (duration==0).all()
                offset=len(ids)
                ids=torch.cat([ids,torch.stack([s,d],1).flatten()])
                assert len(ids)==REF+2*admit.cursor
                rec['random']=prior
                epochs.append((pick,offset,rec))
            actions=alg.act(obs)
            draw.tick=step+1
            obs,reward,done,extras=env.step(actions)
            alg.process_env_step(obs,reward,done,extras)
            faults+=term('solver_fault').long().sum()
            flags=torch.stack([term(k) for k in FLAGS],dim=1).bool()
            live=~terminal.any(1)
            ended=done.flatten().bool()
            torch._assert_async((~live|(flags.any(1)==ended)).all(),'missing or stale terminal flags')
            terminal|=flags&(live&ended)[:,None]
            copier.restore(ended)
        if t==0 and early:
            copy_history(st,early,s,d)
        alg.compute_returns(obs)
        assert st.step==32
        adv=(st.returns-st.values).squeeze(-1)
        live,active=mask(active,st.dones[...,0].bool())
        assert torch.equal(active,~terminal.any(1))
        duration+=live.long().sum(0)
        mass=adv*live
        if rec is not None:
            if t==0:
                # Each row of the tally uses its own GAE along the identical shared prefix.
                # Their difference already includes all effects of the early decision.
                p=credit(alg,st,t,early,adv,mass,s,d,rec,audit)
                assert torch.isfinite(p).all()
                del p
            else:
                snapshot(st,0,s,d,rec)
        probe=SignedProbe(st,entry['seed']+5+t) if audit else None
        add_paths(alg.actor,st,ids,mass,tally[:len(ids)],probe)
        if probe is not None and probe.n:
            evidence.append(dict(t=t,**probe.check(alg.actor,st)))
        st.clear()
    assert faults.item()==0,('SOLVER_FAULT',faults.item())
    assert not active.any() and 1<=duration.min() and duration.max()<=350
    assert terminal.any(1).all()
    counts=admit.finish()
    summary=[]
    for pick,offset,rec in epochs:
        s,d=pick.source,pick.destination
        age=rec['age']
        post=duration[torch.stack([s,d],1)]-age
        assert ((post>0)&(post<=350-age)).all()
        rays=tally[offset:offset+2*len(s)]
        savings=reduce(rays,s,d,duration,origin,centers,factor)
        assert torch.isfinite(savings).all()
        rec.update(steps=post.cpu(),gain=savings)
        summary.append(dict(at=age,union=len(s),selected=rec['selected'],available=rec['available']))
    base=reference(tally,ref,duration,origin,centers,factor)
    entry.update(end=random_stamp(dev),drawn=draw.total,proof=evidence,early=early,reference=base,
                 counts=counts,union=admit.cursor,epochs=summary,policy=key,arms=list(admit.plans))
    extra=dict(order=order.cpu(),origin=origin.cpu(),slot=original.cpu(),task=task.cpu(),duration=duration.cpu(),
               flags=list(FLAGS),terminal=terminal.cpu(),panels=[r for _,_,r in epochs])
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
    assert method=='judge' and (start,blocks) in ((10900,4),(10000,128),(10128,128),(10256,128))
    early=int(os.environ['SEQUENCE_EARLY'])
    proof=os.environ['SEQUENCE_DECISION']
    assert len(proof)==64 and early in (0,8,16,24)
    if start==10900:
        assert early==8 and proof=='0'*64
    else:
        from sequence_schedule import early_choice
        formal=Path(os.environ['SEQUENCE_FILE'])
        assert digest(formal)==proof and proof!='0'*64
        assert early==early_choice(json.loads(formal.read_bytes())['stats'])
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
        entry,extras=block(runner,copier,i,net,head,centers,scale,start==10900,early)
        if head is not None:
            entry['head']=os.environ['FORK_PIN']
        assert get_state()==initial
        entry.update(actor=START,table=TABLE,risk=risk,nets=initial,arm=method,calibration=pin,decision=proof)
        if extras is not None:
            pack=path/f'fit-{i}-{rank}.pt'
            with pack.open('xb') as f:
                torch.save(extras,f)
            entry['file']=digest(pack)
        with (path/f'block-{i}-{rank}.json').open('x') as f:
            json.dump(entry,f,sort_keys=True,allow_nan=False)
        print('FROZEN_BLOCK',rank,i,entry.get('counts',[]),entry['early'],entry['union'],
              max((x['full_relative'] for x in entry['proof']),default=0),
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('FROZEN_END',rank,method,blocks,initial,flush=True)

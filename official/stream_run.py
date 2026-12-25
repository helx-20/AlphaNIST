"""A continuing rollout with independent per-rule eligibility and shared measured suffixes."""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from cycle_rollout import begin,full_gradient,DIM
from cycle_expand import denominator,POLICY
from fork_head import load_frozen,forecast
from freeze_rollout import make_score
from single_cost import SignedProbe
from state_risk import digest
from stream_credit import replicate,verify,tracked
from stream_order import Stream,CHECK,CLOCK,FULL,FIRST,STOP,END,REF,ROOM,score
from stream_scores import Scores
from target_training import fingerprint


def decide(alg,obs,head,rule,t,age,w,audit):
    cloud=obs['perception'].reshape(FULL,768,3)[:,::16].flatten(1)
    x=torch.cat((obs['policy'],cloud),1)
    assert x.shape==(FULL,294) and not alg.critic.is_recurrent
    value=alg.critic(obs).flatten()
    assert torch.isfinite(value).all()
    pred=forecast(head,x,value,age)
    z=score(pred,w)
    pick=rule.choose(t,age,z)
    record=dict(t=t,src=pick.source.cpu(),dst=pick.destination.cpu(),
                use=pick.membership.cpu(),ages=pick.ages.cpu(),fresh=pick.fresh,k=pick.k,
                taken=pick.taken,pred=pred.cpu(),scores=z.cpu())
    if audit:
        record.update(x=x.cpu(),value=value.cpu())
    return pick,record


def ledger(draw,order,ages,slots,term):
    # Reset log contains the frame at END that never produces an action.
    rec=torch.cat(draw.requests).long()
    assert rec.shape==(draw.total,2)
    assert (rec[:,0]>=0).all() and (rec[:,0]<(END+1)*FULL).all()
    assert ((rec[:,0]//FULL).diff()>=0).all()
    t=rec[:,0]//FULL
    j=rec[:,0]%FULL
    assert torch.equal((rec[:,0]).sort().values,torch.where(
        torch.cat((torch.ones_like(term[:1]),term)).flatten())[0])
    assert (term.sum()+FULL).item()==draw.total
    u=torch.cat(draw.tape)[:draw.total]
    assert torch.equal(torch.searchsorted(draw.cdf,u,right=True),rec[:,1])
    core=order
    ticks=torch.arange(END,device=ages.device)[:,None]
    a=ages[:,core].long()
    b=ticks-a
    assert (a>=0).all() and (a<350).all() and (b>=0).all()
    assert torch.equal(a[1:]==0,term[:-1,core])
    assert (term[:-1,core]|(b[1:]==b[:-1])).all()
    by_birth=slots.new_full((END+1,FULL),-1)
    by_birth[t,j]=rec[:,1].to(by_birth)
    assert torch.equal(slots[:,core],by_birth[b,core[None,:]])
    return dict(resets=rec.int().cpu(),uniforms=u.cpu().clone())


def counts(ages,idx):
    return int((ages[FIRST:STOP,idx]==0).sum())


@torch.no_grad()
def block(runner,copier,index,head,centers,scale,audit,early,components=None,*,checks=CHECK,clock=CLOCK,full_backward=False,policy_digest=POLICY,noise_factory=None,reference_count=REF):
    select,account,decider=(Stream,Scores,decide) if components is None else components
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
    ages=torch.empty((END,FULL),device=dev,dtype=torch.int32)
    slot=torch.empty_like(ages)
    done=torch.empty_like(ages,dtype=torch.bool)
    faults=order.new_zeros(())
    term=raw.termination_manager.get_term
    scoring=centers is not None
    assert noise_factory is None or scoring
    noise=noise_factory(dev) if noise_factory is not None else None
    if scoring:
        rule=select(order,index,entry['rank'],early)
        factor,policy=scale
        assert policy==policy_digest
        bank=account(order,centers,factor)
        assert reference_count in (128,REF,640)
        bank.ref=order[:reference_count]
        bank.full_backward=full_backward
        if full_backward:
            assert torch.get_float32_matmul_precision()=='high'
            entry['backward']='highest'
        core=torch.cat((order[:reference_count],rule.pool))
    else:
        core=order
        gradient=torch.zeros(DIM,device=dev,dtype=torch.double)
        mass=torch.zeros((),device=dev,dtype=torch.double)
        duration=0
    proof=[]
    log=[]
    stamps=[]
    for t in range(0,END,32):
        stamps.append(random_stamp(dev))
        events=[]
        for k in range(t,t+32):
            if scoring and k in checks:
                prior=random_stamp(dev)
                w=draw.ratio[copier.acc.sampled_slots.long()]
                pick,r=decider(alg,obs,head,rule,k,raw.episode_length_buf.long(),w,audit)
                r['random']=prior
                log.append(r)
                if k in clock:
                    s,d=pick.source,pick.destination
                    r['offset']=len(bank.weights)
                    bank.admit(pick,w[s])
                    if noise is not None:
                        noise.add(pick)
                    events.append((pick,r))
                    if len(s):
                        copier.copy(s,d,obs)
                assert random_stamp(dev)==prior
            ages[k].copy_(raw.episode_length_buf)
            slot[k].copy_(copier.acc.sampled_slots)
            actions=alg.act(obs) if noise is None or k<FIRST else noise.act(alg,obs,k)
            draw.tick=k+1
            obs,reward,ended,extras=env.step(actions)
            alg.process_env_step(obs,reward,ended,extras)
            faults+=term('solver_fault').long().sum()
            done[k].copy_(ended.flatten().bool())
            if noise is not None and k>=FIRST:
                unsafe=term('abnormal')|term('assembly_contact_force')|term('oob')
                noise.done(done[k],term('success'),unsafe)
            copier.restore(done[k])
        assert st.step==32 and torch.equal(done[t:t+32],st.dones[...,0].bool())
        if t<FIRST:
            # No pre-warm score or return carries over a 32-step boundary.
            st.clear()
            continue
        for pick,_ in events:
            replicate(st,t,pick)
        alg.compute_returns(obs)
        adv=(st.returns-st.values).squeeze(-1)
        assert torch.isfinite(adv).all()
        a=ages[t:t+32]
        ids=slot[t:t+32]
        if not scoring:
            keep=tracked(t,a)
            if keep.any():
                w=draw.ratio[ids.long()]*keep
                mass.add_(w.double().sum())
                duration+=int(keep.sum())
                full_gradient(alg.actor,st,w*adv,gradient)
        else:
            for p,r in events:
                r['error']=verify(adv,st,t,p)
                j=p.tick-t
                paired=torch.stack((p.source,p.destination),1)
                r['actions']=st.actions[j,paired].cpu()
                r['dist']=[v[j,paired].cpu() for v in st.distribution_params]
            probe=None
            if audit:
                error=Path(f"rejected-{index}-{entry['rank']}-{t}.pt")
                probe=SignedProbe(st,entry['seed']+5+t,full_backward=full_backward,evidence=error)
            bank.segment(t,alg.actor,st,adv,a,ids,draw.ratio,probe)
            if full_backward:
                assert torch.get_float32_matmul_precision()=='high'
            if probe is not None and probe.n:
                proof.append(dict(t=t,**probe.check(alg.actor,st)))
        st.clear()
    assert faults.item()==0,('SOLVER_FAULT',faults.item())
    assert len(stamps)==END//32
    extra=ledger(draw,core,ages,slot,done)
    extra.update(order=order.cpu(),initial_task=task.cpu(),origin=origin.cpu(),rng=stamps)
    entry.update(end=random_stamp(dev),drawn=draw.total,proof=proof,early=early)
    if not scoring:
        assert gradient.isfinite().all() and float(mass)>0
        extra.update(gradient=gradient.cpu())
        entry.update(births=counts(ages,order),mass=float(mass),steps=duration,union=0)
    else:
        size=rule.finish()
        assert len(log)==len(checks) and size==len(bank.weights)
        ref,steps,gain=bank.result()
        assert len(ref['birth'])==counts(ages,order[:reference_count]) and len(gain)==size
        entry.update(births=counts(ages,rule.pool),refs=len(ref['birth']),union=size,
                     counts=[sum(r['taken'][j] for r in log if r['t']>=FIRST) for j in range(len(rule.methods))],
                     arms=list(rule.methods),policy=policy)
        extra.update(panels=log,reference=ref,steps=steps,gain=gain)
        if noise is not None:
            extra['coupling']=noise.finish(steps)
        if components is not None:
            extra.update(bank.breakdown())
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
    assert (start,blocks) in {'calibrate':((12900,1),(12000,16)),
                              'judge':((12910,4),(12100,96),(12196,96),(12292,96))}[method]
    early=int(os.environ['SEQUENCE_EARLY'])
    proof=os.environ['SEQUENCE_DECISION']
    assert len(proof)==64 and early in (0,8,16,24)
    if method=='calibrate':
        assert early==0 and proof=='0'*64
    elif start==12910:
        assert early==8 and proof=='0'*64
    else:
        from sequence_schedule import early_choice
        formal=Path(os.environ['SEQUENCE_FILE'])
        assert digest(formal)==proof and proof!='0'*64
        assert early==early_choice(json.loads(formal.read_bytes())['stats'])
    head=load_frozen(os.environ['FORK_FILE'],os.environ['FORK_PIN'],runner.env.device)
    get_state=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=get_state()
    pin=os.environ['CYCLE_PIN']
    assert digest(Path(os.environ['CYCLE_FILE']))==pin
    assert (head['actor'],head['law'],head['risk'],head['nets'],head['pin'])==(
            START,TABLE,risk,initial,pin)
    assert tuple(head['model'])==tuple(net.state_dict())
    assert all(torch.equal(a,head['model'][k]) for k,a in net.state_dict().items())
    h=centers=scale=None
    if method=='judge':
        h=os.environ['STREAM_PIN']
        p=Path(os.environ['STREAM_CENTER'])
        assert digest(p)==h
        z=torch.load(p,map_location=runner.env.device,weights_only=True)
        assert digest(p)==h and (z['actor'],z['table'],z['risk'],z['nets'],z['head'],z['pin'])==(
            START,TABLE,risk,initial,os.environ['FORK_PIN'],pin)
        assert z['indices']==([12900] if start==12910 else list(range(12000,12016)))
        centers=z['centers']
        assert len(centers)==2
        assert all(t.shape==(DIM,) and t.dtype==torch.double and t.isfinite().all() for t in centers)
        scale=denominator(os.environ['NIST_CONTINUE'],alg.actor,runner.env.device)
    print('FROZEN_START',rank,START,TABLE,risk,initial,method,blocks,start,pin,h,flush=True)
    for i in range(start,start+blocks):
        entry,extras=block(runner,copier,i,head,centers,scale,start==12910,early)
        entry['center']=h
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

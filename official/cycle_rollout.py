"""Measure linear first-episode scores. Nothing in this module performs a policy update."""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from cycle_rule import FULL,MAX,REF,POP,TIMES,METHODS,select,mask,lengths,centered
from freeze_rollout import make_score
from single_cost import wide_paths,SignedProbe
from state_risk import digest
from target_training import fingerprint

DIM=1749136
STEPS=352


def begin(env,copier,index,rank):
    from grow_source import random_stamp
    acc=copier.acc
    target=acc.target_training
    draw=target.draw
    assert not draw.at
    device=torch.device(env.device)
    seed=7700000+index*20+rank
    torch.cuda.manual_seed(seed)
    lane_rng=torch.Generator(device=device).manual_seed(seed+4)
    order=torch.randperm(FULL,generator=lane_rng,device=device)
    draw.generator.manual_seed(seed+2)
    draw.buffer=draw.q[:0]
    draw.tape.clear()
    draw.requests.clear()
    draw.tick=0
    draw.total=0
    draw.counts.zero_()
    draw.draws[0].zero_()
    acc.episode_ratio.fill_(1.)
    copier.restore(torch.ones(FULL,device=device,dtype=torch.bool))
    copier.warm.zero_()
    obs,_=env.reset()
    assert not env.unwrapped.episode_length_buf.any() and draw.total==FULL and (acc.episode_ratio==1).all()
    assert torch.equal(draw.requests[0][:,1].long(),acc.sampled_slots.long())
    assert fingerprint([copier.mu,copier.friction])==target.material
    origin=draw.ratio[acc.sampled_slots.long()].clone()
    task=acc.sampled_cells.long().clone()%5
    data=dict(index=index,rank=rank,seed=seed,initial=fingerprint([acc.sampled_slots]+
              [obs[k] for k in sorted(obs.keys())]),assignment=fingerprint([order,origin,task]),
              random=random_stamp(device),material=target.material)
    return obs,order,origin,task,data


def full_gradient(actor,st,mass,accum):
    """Sum the complete first episodes only. Preserve width and collection random state."""
    device=mass.device
    gap=mass.new_zeros(())
    pars=[p for p in actor.parameters() if p.requires_grad]
    assert accum.shape==(DIM,) and mass.shape==(32,FULL)
    with torch.enable_grad(),torch.random.fork_rng(devices=[device.index]):
        for t in range(32):
            actor(st.observations[t],stochastic_output=True)
            ll=actor.get_output_log_prob(st.actions[t]).flatten()
            gap=torch.maximum(gap,(ll.detach()-st.actions_log_prob[t].flatten()).abs().max())
            loss=-(ll*mass[t]).sum()
            out=torch.autograd.grad(loss,pars)
            accum.add_(torch.cat([g.flatten() for g in out]))
    assert gap==0. and torch.isfinite(accum).all(),gap.item()


def add_paths(actor,st,ids,raw,tally,probe=None):
    """Accumulate whole-path vectors in trajectory order, without duplicating subsequent starts."""
    assert raw.shape==(32,FULL) and len(ids)==len(tally)
    live=torch.where((raw[:,ids]!=0).any(0))[0]
    for loc in live.split(128):
        if not len(loc):
            continue
        ix=ids[loc]
        path=ix[:,None].expand(-1,32)
        c=raw[:,ix].T
        z=wide_paths(actor,st,path,c)
        if probe is not None:
            probe.accumulate(path,c,z)
        torch._assert_async(torch.isfinite(z).all(),'bad gradient')
        tally[loc]=tally[loc]+z
        del z


def scores(alg,obs,net,timer):
    cloud=obs['perception'].reshape(FULL,768,3)[:,::16].flatten(1)
    feats=torch.cat((obs['policy'],cloud),1)
    p=net(feats).softmax(1)
    s=timer.score(feats,p[:,1])
    val=alg.critic(obs).flatten()
    assert not alg.critic.is_recurrent and torch.isfinite(val).all()
    return s,p[:,1:].sum(1).clamp(0.,1.),val


def summarize(ref,src,dst,all_y,origin,task,duration,choice,center,at):
    left,right=center
    ref_g=all_y[:REF]
    rc=centered(ref_g,duration[ref],origin[ref],left,right)
    assert rc.isfinite().all()
    n=len(src)
    parts=dict(eligible=choice.eligible,reference=dict(count=len(ref),length=int(duration[ref].sum()),
               variance=float(rc.sum()),weight=float(origin[ref].double().sum())),at=at)
    if n==0:
        parts.update(forks=[],members=[])
        return parts
    dt=duration[src]-duration[dst]
    grad=all_y[REF:REF+n]-all_y[REF+n:]
    gain=centered(grad,dt,origin[src],left,right)/4
    time=torch.stack((duration[src]-at,duration[dst]-at),1)
    assert (time>=1).all() and (time<=350-at).all() and torch.isfinite(gain).all()
    rows=torch.stack((src,dst,task[src],origin[src],time[:,0],time[:,1],gain,choice.estimated),1)
    parts.update(forks=rows.tolist(),members=choice.use.int().tolist())
    return parts

@torch.no_grad()
def block(runner,copier,index,net,timer,centers,tables,audit=False,head=None,scale=None):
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
    parts={}
    evidence=[]
    endpoints=None
    fact=index>=5000
    if fact:
        if index>=8000:
            if os.environ.get('FROZEN_SURPLUS')=='yes':
                import cycle_recheck as cycle_factor
            else:
                import cycle_expand as cycle_factor
            assert scale is not None
        elif index>=7000:
            import cycle_price as cycle_factor
        else:
            import cycle_factor
        assert centers is not None and head is not None
    cal=centers is None
    at=TIMES[index%4]
    if cal:
        accum=torch.zeros(DIM,device=dev,dtype=torch.double)
    else:
        ref=order[:REF]
        ids=ref.clone()
        tally=torch.zeros((REF,DIM),device=dev)
    for t in range(0,STEPS,32):
        torch._assert_async((raw.episode_length_buf[active]==t).all(),'wrong eligibility')
        if t in TIMES and (cal or t==at):
            mix,p,val=scores(alg,obs,net,timer)
            if cal:
                idx=torch.where(active)[0]
                parts[t]=idx,val[idx],p[idx]
            else:
                est=lengths(tables[t],val,p)
                # Compute all scores before either action is taken.
                cloud=obs['perception'].reshape(FULL,768,3)[:,::16].flatten(1)
                features=torch.cat((obs['policy'],cloud),1)
                assert features.shape==(FULL,294)
                learned=None
                if head is not None:
                    from fork_head import forecast,merit
                    pred=forecast(head,features,val,order.new_full(order.shape,t))
                    learned=merit(pred,origin)
                if fact:
                    grid=cycle_factor.columns(origin,pred)
                    assert torch.equal(learned,grid[:,-1])
                    choice=cycle_factor.select(order,active,grid,est)
                    endpoints=cycle_factor.Endpoints(choice.source,choice.destination)
                else:
                    choice=select(order,active,origin,mix,p,est,learned=learned)
                src,dst=choice.source,choice.destination
                branch=dict(x=features[src].cpu(),age=t,src=src.cpu(),dst=dst.cpu(),
                    key=copier.acc.sampled_slots[src].cpu(),val=val[src].cpu(),p=p[src].cpu(),
                    temporal=timer.observed[src].cpu(),estimate=est[src].cpu(),
                    observed={k:z[src].cpu() for k,z in obs.items()})
                if head is not None:
                    branch['panel']={k:y.cpu().clone() for k,y in dict(x=features,v=val,p=p,
                            active=active,origin=origin,estimate=est,order=order,
                            y=pred,score=learned).items()}
                if fact:
                    branch['panel']['grid']=grid.cpu()
                if len(src):
                    copier.copy(src,dst,obs)
                    active[dst]=True
                    duration[dst]=t
                ids=torch.cat((ref,src,dst))
                assert len(ids)==len(ids.unique())
                tally=torch.cat((tally,tally.new_zeros((2*len(src),DIM))))
                entry.update(order=fingerprint([order]),scores=fingerprint([mix,p,val,est]))
        for step in range(t,t+32):
            actions=alg.act(obs)
            draw.tick=step+1
            obs,reward,done,extra=env.step(actions)
            alg.process_env_step(obs,reward,done,extra)
            faults+=term('solver_fault').long().sum()
            if endpoints is not None:
                endpoints.step(term,done)
            copier.restore(done.bool().flatten())
        alg.compute_returns(obs)
        assert st.step==32
        adv=(st.returns-st.values).squeeze(-1)
        live,active=mask(active,st.dones[...,0].bool())
        duration+=live.long().sum(0)
        mass=adv*live
        if not cal and t==at:
            both=torch.stack((src,dst),1)
            branch.update(adv=adv[0,both].cpu(),actions=st.actions[0,both].cpu(),
                         dist=[z[0,both].cpu() for z in st.distribution_params])
            for z in branch['dist']:
                assert torch.allclose(z[:,0],z[:,1],rtol=0.,atol=1.e-5)
        if cal:
            full_gradient(alg.actor,st,mass*origin.to(mass),accum)
        else:
            check=SignedProbe(st,entry['seed']+5+t) if audit else None
            add_paths(alg.actor,st,ids,mass,tally,check)
            if check is not None and check.n:
                evidence.append(dict(t=t,**check.check(alg.actor,st)))
        st.clear()
    assert faults.item()==0,('SOLVER_FAULT',faults.item())
    assert not active.any() and 1<=duration.min() and duration.max()<=350
    entry.update(end=random_stamp(dev),drawn=draw.total,proof=evidence)
    if cal:
        wt=(duration.double()*origin.double()).sum()
        stats={t:torch.stack((v,p,duration[i]-t),1).cpu() for t,(i,v,p) in parts.items()}
        assert all(len(a)>0 and a[:,2].min()>=1 for a in stats.values())
        entry.update(counts=[len(stats[t]) for t in TIMES],time=float(wt),steps=int(duration.sum()))
        return entry,dict(vector=accum.cpu(),time=wt.cpu(),parts=stats)
    entry.update(summarize(ref,src,dst,tally,origin,task,duration,choice,centers,at))
    if fact:
        branch.update(endpoints.close(at,duration))
        entry['rules']=list(cycle_factor.RULES)
        if index>=8000:
            entry['linear']=cycle_factor.linear_view(tally,ref,src,dst,duration,origin,centers,scale)
    return entry,branch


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
    net,timer=make_score(runner.env.device,target)
    path=Path(os.environ['NIST_TARGET_DIR'])
    method=os.environ['FROZEN_ARM']
    start=int(os.environ['FROZEN_BEGIN'])
    blocks=int(os.environ['FROZEN_COUNT'])
    head=None
    if start>=4000:
        from fork_head import load_frozen
        assert method=='judge' and (start,blocks) in ((4000,32),(4032,32),(4200,4),(5000,32),(5032,32),(5200,4),
                                                      (7000,32),(7032,32),(7200,4),
                                                      (8000,128),(8128,128),(8900,4),(8910,4))
        head=load_frozen(os.environ['FORK_FILE'],os.environ['FORK_PIN'],runner.env.device)
    else:
        assert (start,blocks) in {
            'calibrate':((2000,16),(2200,1)),
            'judge':((3000,64),(3000,32),(3032,32),(3200,4))
        }[method]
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
    scale=None
    if start>=8000:
        from cycle_expand import denominator
        scale=denominator(os.environ['NIST_CONTINUE'],alg.actor,runner.env.device)
    for i in range(start,start+blocks):
        pilot=(i>=8900 if start>=8000 else i%1000>=200)
        entry,extras=block(runner,copier,i,net,timer,centers,tables,pilot,head,scale)
        if 7000<=i<8000 or os.environ.get('FROZEN_SURPLUS')=='yes':
            from cycle_price import CHECK
            entry['price']=CHECK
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

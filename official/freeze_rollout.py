"""Frozen on-policy rollout diagnostic using the exact open 72k start."""
import os
from pathlib import Path
import torch
import torch.distributed as dist

from freeze_gradient import targets,vector
from freeze_choice import choose


def make_score(device,target):
    from cause_risk import network
    from state_risk import load
    from temporal_rank import TemporalRank
    from refresh_fit import signature
    prefix=Path(os.environ['NIST_RISK_PREFIX'])
    with torch.random.fork_rng(devices=[torch.device(device).index]):
        net=network(prefix.with_name('StableEqual20.pt'),load(prefix.with_suffix('.pt'))['summary'],device)
        net.load_state_dict(target.parent_model,strict=True)
        net.requires_grad_(False).eval()
        assert signature(net.state_dict())==target.proposal['model']
        timer=TemporalRank('softtime',prefix.with_name('StableAhead8.pt'),device)
    return net,timer


@torch.no_grad()
def batch(runner,method,index,net,timer,copier,warm,at=None,experiment=None):
    from light_split import transfer
    from branch_bootstrap import truncate
    from target_training import fingerprint
    from grow_source import random_stamp
    alg=runner.alg
    env=runner.env
    raw=env.unwrapped
    acc=copier.acc
    target=acc.target_training
    draw=target.draw
    device=torch.device(env.device)
    rank=dist.get_rank()
    seed=7700000+index*20+rank
    assert device.type=='cuda' and not draw.at and alg.storage.step==0 and not alg.rnd
    # Each block gets disjoint reset, action and roulette streams. Only the block
    # index and the rank define these streams, never the identity of an arm.
    torch.cuda.manual_seed(seed)
    coin=torch.Generator(device=device).manual_seed(seed+4)
    draw.generator.manual_seed(seed+2)
    draw.buffer=draw.q[:0]
    draw.tape.clear()
    draw.requests.clear()
    draw.tick=0
    draw.total=0
    draw.counts.zero_()
    draw.draws[0].zero_()
    weight=acc.episode_ratio
    weight.fill_(1.)
    copier.restore(torch.ones_like(weight,dtype=torch.bool))
    copier.warm.zero_()
    obs,_=env.reset()
    assert not raw.episode_length_buf.any() and draw.total==4096 and (weight==1).all()
    assert torch.equal(draw.requests[0][:,1].long(),acc.sampled_slots.long())
    assert fingerprint([copier.mu,copier.friction])==target.material
    entry=dict(index=index,seed=seed,arm=method,warm=warm,
               first=fingerprint([acc.sampled_slots]+[obs[k] for k in sorted(obs.keys())]),
               slots=fingerprint([acc.sampled_slots]),rng=random_stamp(device))
    age=raw.episode_length_buf
    last=torch.zeros_like(age)
    laws=[]
    edges=[]
    activity=[]
    totals=torch.zeros(4,dtype=torch.long,device=device)
    levels=torch.tensor([.25,.5,1.,4./3],device=device)
    term=raw.termination_manager.get_term
    forks=copies=0
    event=None
    spare=os.environ.get('FROZEN_SPARE')=='yes'
    if experiment is not None:
        assert spare and method in ('control','fresh') and at is None
    if spare:
        from fresh_split import allocate,check_fresh,check_reward,rank_failure
        assert at is None and method in ('control','roulette','fresh') and warm%32==0
        entry['allocation']=[]
        renewal=torch.zeros((warm+32,2),device=device,dtype=torch.long)
    for tick in range(warm+32):
        local=tick-warm
        if local==0:
            entry['ages']=torch.bincount(age.long(),minlength=351).tolist()
            entry['incoming']=[int((weight==x).sum()) for x in levels]
            entry['before']=random_stamp(device)
            assert sum(entry['incoming'])==4096 and age.max()<350
        if spare:
            renewal[tick,0]=(age==0).sum()
            if tick:
                torch._assert_async(((age==0)==done).all(),'unmatched renewal flags')
        if tick and tick%8==0 and method!='control' and (at is None or local==at):
            feats=torch.cat((obs['policy'],obs['perception'].reshape(4096,768,3)[:,::16].flatten(1)),1)
            prob=net(feats).softmax(1)
            score=timer.score(feats,prob[:,1])
            origin=draw.ratio[acc.sampled_slots.long()]
            if spare:
                if experiment is None:
                    s=rank_failure(prob,origin)
                    p,quota=allocate(method,age,weight,s,coin)
                else:
                    p,quota=experiment.select(alg,obs,feats,age,weight,origin,coin,local,acc.sampled_cells.long()%5)
                entry['allocation'].append((tick,*quota))
                if method=='fresh':
                    torch._assert_async(done[p.dst].all(),'not a natural renewal')
                if tick==8:
                    entry['initial_wish']=fingerprint([p.src])
            else:
                p=choose(method,acc.sampled_cells.long()%5,age,weight,score,
                         prob[:,1:].sum(1).clamp(0.,1.),origin,coin)
            if at is not None:
                from single_cost import prepare
                assert len(p.src)>0 and event is None and (weight==1).all()
                event=prepare(local,p,score,prob,age,acc.sampled_cells.long()%5,
                              origin,alg.critic,obs)
                entry['pre_slots']=fingerprint([acc.sampled_slots])
                entry['pre_action']=random_stamp(device)
            if len(p.src):
                if local>=0:
                    if method=='fresh':
                        previous=check_fresh(alg.storage,p.dst,local)
                    else:
                        truncate(alg,obs,p.dst,local+32)
                    if local:
                        edges.append((local,p))
                    activity.append([local,len(p.src),len(p.dst)])
                copier.copy(p.src[p.owner],p.dst,obs)
                transfer(weight,last,p)
                if method=='fresh' and local>=0:
                    check_reward(alg.storage,p.dst,local,previous)
                forks+=len(p.src)
                copies+=len(p.dst)
        if spare:
            renewal[tick,1]=(age==0).sum()
        if local>=0:
            w=weight*draw.ratio[acc.sampled_slots.long()]
            laws.append(w)
            if experiment is not None:
                experiment.frame(weight,local)
            actions=alg.act(obs)
        else:
            actions=alg.actor(obs,stochastic_output=True)
        draw.tick=tick+1
        obs,reward,done,extra=env.step(actions)
        if local>=0:
            alg.process_env_step(obs,reward,done,extra)
        done=done.bool().flatten()
        fail=term('abnormal')|term('assembly_contact_force')|term('oob')
        good=term('success')&~fail
        totals[0]+=term('solver_fault').sum()
        if local>=0:
            totals[1]+=done.sum()
            totals[2]+=(done&good).sum()
            totals[3]+=(done&fail).sum()
        copier.restore(done)
        weight.masked_fill_(done,1.)
        last.masked_fill_(done,tick+1)
    assert totals[0].item()==0,('SOLVER_FAULT',totals.tolist())
    mass=torch.stack(laws)
    assert mass.shape==(32,4096) and 0<mass.min() and mass.max()<2.8
    entry.update(totals=totals.tolist(),mass=float(mass.double().sum()),drawn=draw.total,
                 copies=copies,forks=forks,active=activity,end=random_stamp(device))
    if spare:
        assert int(renewal[:,0].sum()+(age==0).sum())==draw.total
        assert int((renewal[:,0]-renewal[:,1]).sum())==(copies if method=='fresh' else 0)
        entry['starts']=renewal.tolist()
        entry['unused_final']=int((age==0).sum())
    variants=targets(alg,obs,edges)
    if method=='fresh':
        variants={'native':variants['native']}
    if at is not None:
        from single_cost import measure_cost
        assert len(activity)==1 and event is not None and entry['incoming']==[0,0,4096,0]
        entry['local_cost']=measure_cost(alg,event,seed+6 if index>=600 else None)
    return entry,mass,{k:a.clone() for k,a in variants.items()}


def measure(runner,trial):
    import json
    from pool_clone import MixedClone
    from target_training import fingerprint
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
    RISK=target.proposal['risk']
    net,timer=make_score(runner.env.device,target)
    path=Path(os.environ['NIST_TARGET_DIR'])
    method=os.environ['FROZEN_ARM']
    begin=int(os.environ['FROZEN_BEGIN'])
    blocks=int(os.environ['FROZEN_COUNT'])
    warm=int(os.environ['FROZEN_WARM'])
    spare=os.environ.get('FROZEN_SPARE')=='yes'
    assert method in (('control','roulette','fresh') if spare else ('control','current','binary','weighted'))
    one=os.environ.get('FROZEN_SINGLE')=='yes'
    scale=os.environ.get('FROZEN_SCALE')=='yes'
    if scale:
        assert method=='control' and not spare and not one and (warm,blocks,begin) in (
            (352,64,500),(352,2,600))
    elif spare:
        assert not one and (warm,blocks,begin) in ((352,64,1000),(352,2,1100),(32,2,1200),(352,1,1250))
    elif one:
        assert method in ('current','weighted')
        assert (warm,blocks,begin) in ((352,64,500),(352,4,600),(32,2,700),(352,1,800))
    else:
        assert (warm,blocks,begin) in ((352,64,0),(352,2,100),(32,2,200),(352,1,250))
    get_state=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=get_state()
    print('FROZEN_START',rank,START,TABLE,RISK,initial,method,warm,blocks,begin,flush=True)
    for i in range(begin,begin+blocks):
        at=(8*(i%4)) if one else None
        entry,w,labels=batch(runner,method,i,net,timer,copier,warm,at)
        if scale:
            from cycle_rollout import full_gradient,DIM
            st=alg.storage
            raw=(st.returns-st.values).squeeze(-1)
            z=torch.zeros(DIM,device=w.device,dtype=torch.double)
            full_gradient(alg.actor,st,raw*w.to(raw),z)
            dist.all_reduce(z)
            assert torch.isfinite(z).all() and z.norm()>0
            gradients={'raw_sum':z}
            err=0.
        elif one:
            err=max(entry['local_cost']['relative_error'])
        else:
            gradients,err=vector(alg,labels,w)
        alg.storage.clear()
        assert get_state()==initial
        entry.update(actor=START,table=TABLE,risk=RISK,nets=initial,rank=rank,replay_max=err)
        with (path/f'block-{i}-{rank}.json').open('x') as f:
            json.dump(entry,f,sort_keys=True,allow_nan=False)
        if not rank and not one:
            with (path/f'gradient-{i}.pt').open('xb') as f:
                torch.save({k:v.cpu() for k,v in gradients.items()},f)
        print('FROZEN_BLOCK',rank,i,entry['incoming'],entry['totals'],entry['copies'],err,flush=True)
    dist.barrier()
    print('FROZEN_END',rank,method,blocks,initial,flush=True)

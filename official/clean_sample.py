"""Freeze the 84k model for two 32-step windows of each independently reset 96-step pool."""
from pathlib import Path
import os
import json
import torch
import torch.distributed as dist
from clean_shadow import replay,steps
from clean_engine import valid
from clean_law import ratio,method,CERT
from target_training import fingerprint
from state_risk import digest

N=4096
ORIGIN='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
RISK='0917720143cc0f25a61cf366ed0740a7f7e2622dbb51a7ed08010734f338d801'
BATCHES=24
ROWS=96
WINDOWS=(0,64)


def serial(part,arm,i):
    assert arm in ('base','both') and part in ('pilot','formal')
    assert 0<=i<(1 if part=='pilot' else BATCHES)
    return (100 if part=='pilot' else 500)+(100 if arm=='both' else 0)+i


def begin(env,target,law,index,rank):
    from target_training import fingerprint
    d,a=target.draw,target.acc
    dev=torch.device(env.device)
    seed=54130000+20*index+rank
    torch.cuda.manual_seed(seed)
    d.generator.manual_seed(seed+2)
    assert not d.at and not d.order
    d.p,d.q,d.cdf,d.ratio,stamp=law
    d.tables=[d.q]
    d.ratios=d.ratio.unsqueeze(0)
    d.buffer=d.q[:0]
    d.tape.clear()
    d.requests.clear()
    d.total=d.tick=0
    d.counts.zero_()
    d.draws[0].zero_()
    a.episode_ratio.fill_(1.)
    target.physical.warm.zero_()
    obs,_=env.reset()
    assert not env.unwrapped.episode_length_buf.any() and d.total==N and (a.episode_ratio==1).all()
    assert torch.equal(d.requests[0][:,1].long(),a.sampled_slots.long())
    assert fingerprint([target.physical.mu,target.physical.friction])==target.material
    return obs,dict(index=index,rank=rank,seed=seed,table=stamp,material=target.material,
                    initial=fingerprint([a.sampled_slots]+[obs[k] for k in sorted(obs.keys())]))


@torch.no_grad()
def sample(runner,target,law,folder,part,i):
    env,alg=runner.env,runner.alg
    st,raw=alg.storage,env.unwrapped
    idx,rank=serial(part,method(),i),dist.get_rank()
    a,d=target.acc,target.draw
    term=raw.termination_manager.get_term
    obs,rec=begin(env,target,law,idx,rank)
    counts=torch.zeros((3,5),dtype=torch.long,device=env.device)
    w=torch.empty((32,N),dtype=torch.float32,device=env.device)
    rec.update(part=part,arm=method(),trial=i,actor=ORIGIN,score=os.environ['CLEAN_SCORE_SHA'],
               screen=CERT,check=[],windows=[])
    for start in range(0,ROWS,32):
        assert st.step==0
        for t in range(start,start+32):
            slots=a.sampled_slots.long()
            w[t-start].copy_(d.ratio[slots])
            act=alg.act(obs)
            d.tick=t+1
            obs,reward,done,extra=env.step(act)
            alg.process_env_step(obs,reward,done,extra)
            stop=done.bool().flatten()
            danger=term('assembly_contact_force')|term('abnormal')|term('oob')
            ok=term('success')&~danger
            counts[start//32].add_(torch.stack([term('solver_fault').sum(),stop.sum(),
                (stop&ok).sum(),(stop&danger).sum(),(stop&~danger&~ok).sum()]))
        alg.compute_returns(obs)
        valid(raw)
        assert st.step==32
        assert steps(alg)==1680020 and torch.isfinite(w).all() and w.min()>0 and w.max()<=2
        rec['check'].append([float(w.double().mean()),float(w.double().square().mean())])
        if start in WINDOWS:
            x,proof=replay(alg,w,idx*2+WINDOWS.index(start),rank,part=='pilot')
            proof.update(start=start)
            if rank==0:
                dest=folder/f'pair-{i}-{start}.pt'
                with dest.open('xb') as f:
                    torch.save(x,f)
                proof.update(sha=digest(dest))
            del x
            rec['windows'].append(proof)
        st.clear()
    assert not counts[:,0].any() and (counts[:,1]==counts[:,2:].sum(1)).all()
    requests=torch.cat(d.requests)
    uniforms=torch.cat(d.tape)[:d.total]
    assert d.tick==ROWS and d.total==N+int(counts[:,1].sum())==len(requests)
    assert torch.equal(requests[:,1].long(),torch.searchsorted(d.cdf,uniforms,right=True))
    assert torch.equal(d.counts,d.draws[0]) and not d.draws[0][d.p==0].any()
    assert not d.at and not d.order
    rec.update(count=counts.tolist(),starts=d.total,slots=int((d.counts>0).sum()),
               first_rng=fingerprint([uniforms[:N]]),resets=fingerprint([requests]))
    return rec


def measure(runner,trial):
    from weighted_ppo import validate
    alg=runner.alg
    assert runner.current_learning_iteration==84001 and runner.env.clip_actions is None
    assert trial.name=='growplain' and (alg.gamma,alg.lam,alg.entropy_coef)==(.995,.9,.006)
    validate(alg)
    assert dist.get_world_size()==2 and alg.is_multi_gpu and alg.actor.training
    rank=dist.get_rank()
    raw=runner.env.unwrapped
    target=raw.event_manager.get_term_cfg('reset_strategies').func.target_training
    dest=Path(os.environ['NIST_TARGET_DIR'])
    assert dest==target.folder and rank+80==raw.cfg.seed
    arm=method()
    part=os.environ['REVIEW_PART']
    assert arm in ('base','both') and part in ('pilot','formal')
    assert os.environ['CLEAN_SCORE_SHA']==(RISK if arm=='both' else '-')
    d=target.draw
    assert digest(Path(os.environ['NIST_CONTINUE']))==ORIGIN
    assert torch.equal(d.ratio,ratio(d.p,d.q).float())
    law=d.p,d.q,d.cdf,d.ratio,fingerprint([d.p,d.q])
    stamp=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=stamp()
    assert steps(alg)==1680020 and alg.learning_rate==5.0625003495952114e-5
    print('SHADOW_BEGIN',rank,part,arm,ORIGIN,initial,law[-1],flush=True)
    for i in range(1 if part=='pilot' else BATCHES):
        rec=sample(runner,target,law,dest,part,i)
        assert stamp()==initial and steps(alg)==1680020 and alg.storage.step==0
        rec['initial_net']=initial
        with (dest/f'window-{i}-{rank}.json').open('x') as f:
            json.dump(rec,f,allow_nan=False,sort_keys=True)
        print('SHADOW_PAIRED',rank,i,rec['starts'],rec['count'][-1],
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('SHADOW_END',rank,part,arm,ORIGIN,initial,flush=True)

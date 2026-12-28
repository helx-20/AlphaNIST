"""Compare the initial (full sweep and first minibatch) policy gradient of three data laws."""
from pathlib import Path
import json
import os
import sys

import torch
import torch.distributed as dist

N=4096
DIM=1749136
STEPS=384
OBSERVE=(0,352)
ARMS=('plain','mildbag','deepbag')
BAGS={'mildbag':'66af579331fe58d313fe3f46359b2b975b609f6a898fabc1222b4dde7ee259e4',
      'deepbag':'3be89f166559068d3812287e627562a21b15664363097e6bac4682023100645d'}


def schedule(trial):
    assert trial in ('pilot','formal')
    return range(971000,971002) if trial=='pilot' else range(972000,972096)


def order(index):
    import itertools
    return list(itertools.permutations(ARMS))[index%6]


def tables(target):
    from target_training import fingerprint
    from more_plan import RECEIPT
    from state_risk import digest,load
    from dense_bag import probability
    import numpy as np
    d=target.draw
    root=Path(os.environ['NIST_TARGET_DIR']).parent/RECEIPT['job']
    path=root/'risk-128000.pt'
    assert digest(path)==RECEIPT['risk']
    risk=load(path)['scores']
    assert fingerprint([risk])==RECEIPT['scores']
    assert fingerprint([d.p,d.q])==RECEIPT['table']
    assert fingerprint([d.ratio])==RECEIPT['ratio']
    out={'plain':(d.p,d.q,d.cdf,d.ratio,RECEIPT['table'])}
    task=d.cells.numpy()%5
    for key,sha in BAGS.items():
        f=Path(os.environ['MEASURE_ROOT'])/('dense97'+key+'.json')
        assert digest(f)==sha
        info=json.loads(f.read_bytes())
        assert info['tag']==key and info['scores']==RECEIPT['scores'] and info['actor']==RECEIPT['actor']
        p,q=[torch.from_numpy(x) for x in probability(task,risk.numpy(),np.array(info['copies']))]
        ratio=(p/q).float()
        assert fingerprint([p,q])==info['table'] and fingerprint([ratio])==info['ratio']
        cdf=q.cumsum(0)
        assert (cdf.diff()>0).all() and abs(float(cdf[-1])-1)<1.e-10
        cdf[-1]=1.
        out[key]=(*(v.to(d.p.device) for v in (p,q,cdf,ratio)),info['table'])
    return out


def begin(env,target,law,index,rank):
    from target_training import fingerprint
    d,a=target.draw,target.acc
    dev=torch.device(env.device)
    seed=97000000+20*index+rank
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


def actor_terms(alg,b):
    from weighted_ppo import terms
    alg.actor(b.observations,masks=b.masks,hidden_state=b.hidden_states[0],stochastic_output=True)
    ll=alg.actor.get_output_log_prob(b.actions)
    entropy=alg.actor.output_entropy
    with torch.no_grad():
        v=alg.critic(b.observations,masks=b.masks,hidden_state=b.hidden_states[1])
    s,_,e=terms(alg,b,ll,v,entropy,b.loss_weight)
    gap=(ll.detach().flatten()-b.old_actions_log_prob.flatten()).abs().max()
    return s+alg.entropy_coef*e,gap


def sweep(alg,draws,pilot):
    """Use original shuffled subsets, no optimizer, no gradient clipping or adaptation."""
    st=alg.storage
    pars=[p for p in alg.actor.parameters() if p.requires_grad]
    dev=st.actions.device
    assert alg.num_mini_batches==4 and sum(x.numel() for x in pars)==DIM
    assert st.step==32 and draws.cursor==32
    raw=st.returns-st.values
    assert torch.allclose(st.advantages,(raw-raw.mean())/(raw.std()+1.e-8),
                          rtol=1.e-5,atol=1.e-6)
    with torch.enable_grad(),torch.random.fork_rng(devices=[dev.index]):
        parts=[]
        gaps=[]
        mass=0.
        for b in draws.batches(4,1):
            loss,gap=actor_terms(alg,b)
            g=torch.cat([x.flatten() for x in torch.autograd.grad(loss,pars)])
            parts.append(g)
            gaps.append(gap)
            mass=mass+b.loss_weight.double().sum()
        assert len(parts)==4 and abs(float(mass)/(N*32)-1)<1.e-7
        vec=torch.stack((torch.stack(parts).mean(0),parts[0]))
        gap=float(torch.stack(gaps).max())
        assert torch.isfinite(vec).all() and gap<.05,gap
        diag=dict(std=raw.std().item(),mean=raw.mean().item(),gap=gap,
                  mass=draws.weights.double().sum().item(),failure=int(draws.failed.sum()))
        if pilot:
            w=draws.weights.double()
            norm=(w*(w.numel()/w.sum())).float()
            ref=torch.zeros_like(g)
            for t in range(32):
                alg.actor(st.observations[t],stochastic_output=True)
                ll=alg.actor.get_output_log_prob(st.actions[t]).flatten()
                assert torch.equal(ll.detach(),st.actions_log_prob[t].flatten())
                objective=ll*st.advantages[t].flatten()+alg.entropy_coef*alg.actor.output_entropy.flatten()
                val=-(objective*norm[t]).mean()
                ref.add_(torch.cat([x.flatten() for x in torch.autograd.grad(val,pars)]),alpha=1/32)
            diag['relative']=float((ref-vec[0]).norm()/ref.norm())
            diag['cosine']=float(torch.nn.functional.cosine_similarity(ref,vec[0],dim=0))
            assert diag['relative']<.01,diag
    dist.all_reduce(vec)
    vec.mul_(.5)
    diag['norm']=vec.double().norm(dim=1).tolist()
    return vec.cpu(),diag


@torch.no_grad()
def capture(runner,target,law,index,rank,pilot):
    from risk_draw import RiskDraw
    from target_training import fingerprint
    env,alg=runner.env,runner.alg
    st=alg.storage
    raw=env.unwrapped
    d,a=target.draw,target.acc
    term=raw.termination_manager.get_term
    obs,rec=begin(env,target,law,index,rank)
    outcomes=torch.zeros(5,dtype=torch.long,device=env.device)
    vectors=[]
    rec['gradients']=[]
    for start in range(0,STEPS,32):
        assert st.step==0
        need=start in OBSERVE
        if need:
            draws=RiskDraw(st,rec['seed']+3,loss=True)
        for step in range(start,start+32):
            if need:
                cells=a.sampled_cells.clone()
                w=d.ratio[a.sampled_slots.long()]
            act=alg.act(obs)
            d.tick=step+1
            obs,reward,done,extra=env.step(act)
            alg.process_env_step(obs,reward,done,extra)
            stop=done.bool().flatten()
            unsafe=term('abnormal')|term('assembly_contact_force')|term('oob')
            ok=term('success')&~unsafe
            outcomes.add_(torch.stack([term('solver_fault').sum(),stop.sum(),
                                      (stop&ok).sum(),(stop&unsafe).sum(),(stop&~ok&~unsafe).sum()]))
            if need:
                draws.record(cells,w,stop&~ok)
        alg.compute_returns(obs)
        if need:
            v,diag=sweep(alg,draws,pilot)
            rec['gradients'].append(dict(first=start,**diag))
            vectors.append(v)
        st.clear()
    assert len(vectors)==len(OBSERVE) and not outcomes[0] and outcomes[1]==outcomes[2:].sum()
    requests=torch.cat(d.requests)
    uniforms=torch.cat(d.tape)[:d.total]
    assert d.tick==STEPS and d.total==N+int(outcomes[1])==len(requests)
    assert torch.equal(requests[:,1].long(),torch.searchsorted(d.cdf,uniforms,right=True))
    assert torch.equal(d.counts,d.draws[0])
    rec.update(count=outcomes.tolist(),starts=d.total,slots=int((d.counts>0).sum()),
               first_rng=fingerprint([uniforms[:N]]),resets=fingerprint([requests]))
    return rec,torch.stack(vectors)


def measure(runner,trial):
    from weighted_ppo import validate
    from target_training import fingerprint
    from state_risk import digest
    from more_plan import START
    alg=runner.alg
    assert runner.current_learning_iteration==84001 and runner.env.clip_actions is None
    assert trial.name=='growplain' and (alg.gamma,alg.lam,alg.entropy_coef)==(.995,.9,.006)
    validate(alg)
    assert dist.get_world_size()==2 and alg.is_multi_gpu and alg.actor.training
    rank=dist.get_rank()
    raw=runner.env.unwrapped
    target=raw.event_manager.get_term_cfg('reset_strategies').func.target_training
    path=Path(os.environ['NIST_TARGET_DIR'])
    assert path==target.folder and rank+80==raw.cfg.seed
    laws=tables(target)
    run=os.environ['METER_PART']
    stamp=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=stamp()
    print('DENSE_BEGIN',rank,run,START,initial,flush=True)
    for i in schedule(run):
        rows={}
        for m in order(i):
            row,x=capture(runner,target,laws[m],i,rank,run=='pilot')
            assert stamp()==initial
            if not rank:
                file=path/f'vector-{i}-{m}.pt'
                with file.open('xb') as f:
                    torch.save(x,f)
                row.update(file=digest(file))
            rows[m]=row
        assert len({v['first_rng'] for v in rows.values()})==1
        with (path/f'report-{i}-{rank}.json').open('x') as f:
            json.dump(dict(actor=START,network=initial,part=run,rows=rows),f,
                      sort_keys=True,allow_nan=False)
        print('DENSE_SAMPLE',rank,i,[(k,v['count']) for k,v in rows.items()],
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('DENSE_END',rank,run,START,initial,flush=True)

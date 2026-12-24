"""Record the actor gradient of a full rollout at the frozen collection policy."""
import torch
import torch.distributed as dist


def normalize(raw):
    x=raw.double().flatten()
    assert x.ndim==1 and x.numel()>1 and torch.isfinite(x).all() and (x>0).all()
    return (x*(x.numel()/x.sum())).float()


def targets(alg,obs,events):
    # The storage contains pre-draw prefix transitions. Bootstrap dropped lanes
    # before copying the simulator, never using a child's rewards for the donor.
    from fork_returns import ForkReturns
    from survival_returns import SurvivorReturns
    st=alg.storage
    assert st.step==32
    results={}
    for name,cls in [('native',ForkReturns),('retained',SurvivorReturns)]:
        if name=='retained' and (not events or all(p.keep.numel()==0 for _,p in events)):
            break
        if not events:
            alg.compute_returns(obs)
        else:
            pool=cls(alg)
            for local,plan in events:
                assert 0<local<32 and len(plan.src)>0
                # Detached replay: use the same edge bookkeeping as record(),
                # without rewinding the live storage.
                from fork_returns import children
                idx=children(plan.src,plan.fan,plan.dst)
                assert local not in pool.edges
                pool.edges[local]=(idx,plan.fan)
                if name=='retained':
                    pool.survivors[local]=plan.keep
            pool.compute(obs)
        results[name]=st.advantages.flatten().detach().clone()
    return results


def vector(alg,rewards,weights,chunk=4096):
    """Both ranks normalize locally, average the gradient, then stop before clipping."""
    st=alg.storage
    n=st.num_transitions_per_env*st.num_envs
    w=normalize(weights)
    assert n%chunk==0 and len(w)==n and st.step==32 and not alg.actor.is_recurrent
    assert alg.entropy_coef==.006 and not alg.normalize_advantage_per_mini_batch
    obs=st.observations.flatten(0,1)
    actions=st.actions.flatten(0,1)
    old=st.actions_log_prob.detach().flatten()
    pars=[p for p in alg.actor.parameters() if p.requires_grad]
    out={k:torch.zeros(sum(p.numel() for p in pars),device=w.device) for k in rewards}
    err=torch.zeros((),device=w.device)
    with torch.enable_grad(),torch.random.fork_rng(devices=[w.device.index]):
        for j in range(0,n,chunk):
            t=slice(j,j+chunk)
            alg.actor(obs[t],stochastic_output=True)
            logp=alg.actor.get_output_log_prob(actions[t]).flatten()
            entropy=alg.actor.output_entropy.flatten()
            assert logp.shape==entropy.shape==(chunk,)
            err=torch.maximum(err,(logp.detach()-old[t]).abs().max())
            ratio=(logp-old[t]).exp()
            bound=ratio.clamp(1-alg.clip_param,1+alg.clip_param)
            for i,(key,a) in enumerate(rewards.items()):
                loss=((torch.maximum(-a[t]*ratio,-a[t]*bound)-alg.entropy_coef*entropy)*w[t]).sum()/n
                grad=torch.autograd.grad(loss,pars,retain_graph=(i<len(rewards)-1))
                out[key].add_(torch.cat([v.flatten() for v in grad]))
    # Never allow a replay mismatch to invoke PPO clipping at the collection policy.
    if err.item()>=.005:
        with torch.no_grad(),torch.random.fork_rng(devices=[w.device.index]):
            replay=[]
            for t in range(32):
                alg.actor(st.observations[t],stochastic_output=True)
                gap=(alg.actor.get_output_log_prob(st.actions[t]).flatten()-st.actions_log_prob[t].flatten()).abs()
                replay.append([int((gap>.0001).sum()),float(gap.mean()),float(gap.max())])
            print('REPLAY_GAPS',replay,flush=True)
    assert err.item()<.005,err.item()
    for v in out.values():
        assert torch.isfinite(v).all()
        if dist.is_initialized():
            assert dist.get_world_size()==2
            dist.all_reduce(v)
            v.mul_(.5)
    return out,err.item()

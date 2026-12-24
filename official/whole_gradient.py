"""Replay a full 32-step PPO batch at the frozen policy. No optimizer call."""
import torch
import torch.distributed as dist
from whole_labels import portions,variants
from freeze_gradient import normalize

DIM=1749136
CANDIDATE=('original','fixed','updated','raw','first','swap')
CONTROL=('original','raw')


@torch.no_grad()
def inspect(st,events,weight,active,control):
    raw=(st.returns-st.values).squeeze(-1)
    adv=st.advantages.squeeze(-1)
    done=st.dones.squeeze(-1).bool()
    assert st.step==32 and raw.shape==weight.shape==(32,4096)
    assert len(active)==32 and sorted(events)==([] if control else [0,8,16,24])
    assert torch.isfinite(raw).all() and torch.isfinite(weight).all() and weight.min()>0
    first,swap,mask,cost=portions(raw,events,done,weight)
    values=variants(raw,adv,first,swap,mask)
    count=torch.stack(active).tolist()
    inside=sum(a+b for _,_,a,b in cost)
    old=sum(count)-inside
    assert old>=0 and sum(count)<=raw.numel() and (not control or sum(count)==0)
    for local,(s,d,_) in sorted(events.items()):
        if not len(s):
            continue
        for v in st.distribution_params:
            assert torch.allclose(v[local,s],v[local,d],rtol=0.,atol=1.e-5)
        assert torch.allclose(st.values[local,s],st.values[local,d],rtol=0.,atol=1.e-5)
        for value in st.observations.values():
            assert torch.equal(value[local,s],value[local,d])
    y=raw-.5*swap
    audit=dict(cost=cost,occupied=count,carried=old,first_steps=int(mask.sum()),
               raw_mean=float(raw.mean()),raw_sd=float(raw.std()),mean=float(y.mean()),sd=float(y.std()),
               changed=int((values['fixed']!=adv).sum()),other_changed=int(((values['updated']!=adv)&~mask).sum()))
    return {k:values[k] for k in (CONTROL if control else CANDIDATE)},audit


def actor_grad(alg,weights,values,*,changes=None):
    st=alg.storage
    assert not alg.actor.is_recurrent and alg.entropy_coef==.006 and alg.clip_param>.01
    n=weights.numel()
    w=normalize(weights).view_as(weights)
    pars=[p for p in alg.actor.parameters() if p.requires_grad]
    device=weights.device
    assert sum(p.numel() for p in pars)==DIM and n==32*4096
    out={k:torch.zeros(DIM,device=device) for k in values}
    if changes is not None:
        assert type(changes) is dict and not changes
        if 'updated' in values:
            changes.update({k:torch.zeros_like(out[k]) for k in ('fixed','updated')})
    gap=w.new_zeros(())
    with torch.enable_grad(),torch.random.fork_rng(devices=[device.index]):
        for t in range(32):
            alg.actor(st.observations[t],stochastic_output=True)
            logp=alg.actor.get_output_log_prob(st.actions[t]).flatten()
            old=st.actions_log_prob[t].flatten().detach()
            entropy=alg.actor.output_entropy.flatten()
            assert logp.shape==old.shape==entropy.shape==(4096,)
            gap=torch.maximum(gap,(logp.detach()-old).abs().max())
            ratio=(logp-old).exp()
            bound=ratio.clamp(1.-alg.clip_param,1.+alg.clip_param)
            for k,adv in values.items():
                # Only the four fork times can have a nonzero first-action term.
                if t%8 and k in ('first','swap'):
                    continue
                if t%8 and k=='fixed':
                    # Same loss as original away from fork times. Add exactly the same vector.
                    out[k].add_(native)
                    continue
                if k in ('raw','first','swap'):
                    loss=-(logp*(weights[t].to(adv)*adv[t])).sum()/n
                else:
                    loss=((torch.maximum(-adv[t]*ratio,-adv[t]*bound)-alg.entropy_coef*entropy)*w[t]).sum()/n
                grad=torch.autograd.grad(loss,pars,retain_graph=True)
                v=torch.cat([p.flatten() for p in grad])
                if k=='original':
                    native=v
                out[k].add_(v)
            if changes:
                # Native entropy terms cancel between two losses on the same lanes.
                # Each rank uses its own already-normalized advantages and step weights.
                for k,v in changes.items():
                    if t%8 and k=='fixed':
                        continue
                    delta=values[k][t]-values['original'][t]
                    loss=-(delta*ratio*w[t]).sum()/n
                    grad=torch.autograd.grad(loss,pars,retain_graph=True)
                    v.add_(torch.cat([p.flatten() for p in grad]))
    assert gap.item()<.005,gap.item()
    assert dist.get_world_size()==2
    for k,v in out.items():
        dist.all_reduce(v)
        v.mul_(.5)
        assert v.isfinite().all() and (v.norm()>0 or k in ('first','swap'))
    if changes:
        for v in changes.values():
            dist.all_reduce(v)
            v.mul_(.5)
            assert v.isfinite().all()
    return out,float(gap)

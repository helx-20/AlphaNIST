"""Per-transition squared actor gradient norms for the feed-forward NIST Gaussian actor."""
import torch
from torch import nn
from shuffle_moment import group_variance


def tensors(actor):
    return tuple(p for p in actor.parameters() if p.requires_grad)


def flat(g):
    return torch.cat([p.flatten() for p in g])


def sq(a):
    return a.detach().double().square().sum(1)


def rows(actor,obs,action,old,adv,w,entropy_coef=.006,eps=.2,probe=()):
    # Only one occurrence of each trainable weight, and no row-mixing layers.
    pars=tensors(actor)
    std=actor.distribution.std_param
    assert std.ndim==1 and std.requires_grad and not actor.activation_checkpointing
    n=len(action)
    assert adv.shape==w.shape==old.shape==(n,)
    events=[]
    seen={id(std)}
    def record(layer,args,out):
        assert len(args)==1 and args[0].ndim==out.ndim==2 and args[0].shape[0]==len(out)==n
        for p in layer.parameters(recurse=False):
            assert p.requires_grad and id(p) not in seen
            seen.add(id(p))
        events.append((layer,args[0].detach(),out))
    handles=[m.register_forward_hook(record) for m in actor.modules() if isinstance(m,(nn.Linear,nn.LayerNorm))]
    try:
        actor(obs,stochastic_output=True)
    finally:
        for h in handles:
            h.remove()
    assert {id(p) for p in pars}==seen and len(events)
    law=actor.distribution._distribution
    scale=law.scale
    assert scale.shape==action.shape==(n,len(std))
    torch._assert_async(((scale==std)&(scale>0)).all(),'active sigma clamp')
    logp=actor.get_output_log_prob(action).flatten()
    entropy=actor.output_entropy.flatten()
    gap=(logp.detach()-old).abs().max()
    ratio=(logp-old).exp()
    policy=w*torch.maximum(-adv*ratio,-adv*ratio.clamp(1.-eps,1.+eps))
    loss=policy-entropy_coef*w*entropy
    adj=torch.autograd.grad(loss.sum(),[e[2] for e in events]+[scale]+list(pars),retain_graph=bool(probe))
    grad=adj[len(events)+1:]
    dv=adj[len(events)]
    core=torch.zeros(n,device=w.device,dtype=torch.double)
    for (layer,a,_),b in zip(events,adj[:len(events)],strict=True):
        if isinstance(layer,nn.Linear):
            core+=sq(b)*(sq(a)+int(layer.bias is not None))
        else:
            assert layer.elementwise_affine and layer.normalized_shape==(a.shape[1],)
            u=torch.nn.functional.layer_norm(a,layer.normalized_shape,eps=layer.eps)
            core+=sq(b*u)
            if layer.bias is not None:
                core+=sq(b)
    # Entropy has no other policy-parameter derivative here.
    entropy_rows=-entropy_coef*w[:,None]/scale.detach()
    no_entropy=dv-entropy_rows
    r=torch.stack((core+sq(dv),core+sq(no_entropy)),1)
    std_at=next(i for i,p in enumerate(pars) if p is std)
    torch._assert_async(torch.isfinite(r).all(),'invalid norm')
    err=[]
    for i in probe:
        for k,u in enumerate([loss,policy]):
            one=flat(torch.autograd.grad(u[i],pars,retain_graph=True))
            q=one.double().square().sum()
            err.append((q-r[i,k]).abs()/q.clamp_min(1.e-24))
    return (flat(grad),r,grad[std_at],no_entropy.sum(0),gap,
            torch.stack(err).max() if err else w.new_zeros(()))


def measure(alg,mass,trial):
    import torch.distributed as dist
    from freeze_gradient import normalize
    st=alg.storage
    assert mass.shape==(32,4096) and st.step==32 and dist.get_world_size()==2
    w=normalize(mass).view_as(mass)
    p=tensors(alg.actor)
    dim=sum(v.numel() for v in p)
    assert dim==1749136 and alg.entropy_coef==.006
    g=torch.zeros(dim,dtype=torch.double,device=w.device)
    squares=g.new_zeros(2)
    sig=g.new_zeros(2,8)
    gap=w.new_zeros(())
    error=w.new_zeros(())
    with torch.enable_grad(),torch.random.fork_rng(devices=[w.device.index]):
        for t in range(32):
            q,r,ds,ds0,diff,norm_error=rows(alg.actor,st.observations[t],st.actions[t],
                st.actions_log_prob[t].flatten().detach(),st.advantages[t].flatten(),w[t],
                alg.entropy_coef,alg.clip_param,(0,145,2201,4095) if trial and t in (0,9,31) else ())
            g+=q.detach()
            squares+=r.sum(0)
            sig+=torch.stack([ds,ds0])
            gap=torch.maximum(gap,diff)
            error=torch.maximum(error,norm_error.to(error))
    assert gap.item()<.005 and error.item()<5.e-4,(gap,error)
    n=mass.numel()
    g/=n
    sig/=n
    a=float(g.square().sum())
    b=float(a-sig[0].square().sum()+sig[1].square().sum())
    meta=dict(full2=[a,b],sum2=squares.tolist(),gap=float(gap),error=float(error),
              conditional=[group_variance(n,float(y),m) for y,m in zip(squares,(a,b))])
    dist.all_reduce(g)
    g*=.5
    assert g.isfinite().all() and g.norm()>0.
    return g.float(),meta

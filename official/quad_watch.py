"""Measure a four-worker update without storing parameters, observations, or gradients."""
import torch
import torch.distributed as dist
from run_event import event


def joined(module):
    gradients=[p.grad for p in module.parameters() if p.requires_grad]
    assert gradients and all(g is not None and g.dtype==torch.float32 for g in gradients)
    return torch.cat([g.detach().flatten() for g in gradients])


@torch.no_grad()
def audit_before(alg):
    assert alg.gpu_world_size==dist.get_world_size()==4 and alg.is_multi_gpu
    out=[]
    for m in (alg.actor,alg.critic):
        # Double precision, one flat vector rather than the runtime reduction buckets.
        candidate=joined(m).double()
        dist.all_reduce(candidate,op=dist.ReduceOp.SUM)
        out.append(candidate/4.)
    return out


def discrepancy(actual,expected):
    value=actual.double()
    ref=expected.norm()
    assert torch.isfinite(value).all() and torch.isfinite(ref) and ref>0.
    delta=(value-expected).norm()/ref
    assert float(delta)<2.e-5,float(delta)
    return float(ref),float(delta)


@torch.no_grad()
def check(alg,expected,step,after):
    assert 1<=step<=20 and alg.pool_update==1 and alg.max_grad_norm>0
    stats=[]
    for m,ref in zip((alg.actor,alg.critic),expected,strict=True):
        if after:
            ref=ref*(alg.max_grad_norm/(ref.norm()+1.e-6)).clamp_max(1.)
        stats.append(discrepancy(joined(m),ref))
    event('FOUR_REDUCTION',dist.get_rank(),step,int(after),stats)


@torch.no_grad()
def report(alg,trace):
    assert len(trace)==20 and dist.get_world_size()==4
    tensors=[alg.actor.obs_normalizer.count,alg.critic.obs_normalizer.count]
    count=13369475072+524288*alg.pool_update
    assert all(int(x)==count for x in tensors)
    assert alg.desired_kl==.01
    # Coefficients are measured after rank reduction. LR is the actual shared float32 value.
    if dist.get_rank()==0:
        event('FOUR_ADAPT',alg.pool_update,count,[(float(v),rate) for v,rate in trace])

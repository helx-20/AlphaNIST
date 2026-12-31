"""Read-only audit of the local Gaussian contributions used by the original PPO adaptive rule."""
import json
import os
from pathlib import Path
import torch


def parts(old,new,kl,w):
    a,b=old
    c,d=new
    assert a.shape==b.shape==c.shape==d.shape==(len(w),8)
    assert w.ndim==kl.ndim==1 and kl.shape==w.shape
    assert a.dtype==b.dtype==c.dtype==d.dtype==kl.dtype==w.dtype==torch.float32
    p=torch.distributions.Normal(a,b)
    q=torch.distributions.Normal(c,d)
    all_kl=torch.distributions.kl_divergence(p,q)
    assert torch.equal(all_kl.sum(-1),kl)
    # All movement in these checks is measured on the actual minibatch, including its weights.
    avg=lambda z:(z.double()*w.double()[:,None]).mean(0)
    assert (w>0).all() and (b>0).all() and (d>0).all()
    assert torch.equal(b,b[0].expand_as(b)) and torch.equal(d,d[0].expand_as(d))
    var=(b[0].double()/d[0].double()).square()
    vs=.5*(var-1-var.log())*w.double().mean()
    ms=avg((a.double()-c.double()).square())
    ks=.5*ms/d[0].double().square()
    k=avg(all_kl)
    torch.testing.assert_close(k,vs+ks,rtol=4e-6,atol=2e-7)
    assert torch.isfinite(k).all()
    return dict(n=len(w),weight=w.double().mean().item(),
                value=(w*kl).mean().item(),dim=k.tolist(),motion=ms.tolist(),
                old=b[0].tolist(),new=d[0].tolist())


@torch.inference_mode()
def observe(alg,batch,kl,w,measured,previous,i):
    assert alg.is_multi_gpu and alg.gpu_world_size==2 and alg.gpu_global_rank in (0,1)
    assert alg.desired_kl==.01 and alg.entropy_coef==.006 and len(w)==32768
    assert 1<=alg.pool_update<=36 and 0<=i<20
    rng=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state()
    rec=parts(batch.old_distribution_params,alg.actor.output_distribution_params,kl,w)
    rec.update(rank=alg.gpu_global_rank,iter=alg.pool_update,sub=i+1,
               lr0=previous,lr1=alg.learning_rate,pooled=measured.item())
    out=Path(os.environ['NIST_TARGET_DIR'])/('kl-part-%d.jsonl'%alg.gpu_global_rank)
    assert out.name.startswith('kl-part-') and out.parent.name in ('KlwpickGrowplainS82U36','KlmixedGrowplainS82U36')
    with out.open('x' if (alg.pool_update,i)==(1,0) else 'a') as f:
        print(json.dumps(rec,allow_nan=False,separators=(',',':')),file=f)
    assert torch.equal(rng,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())

"""Read-only minibatch measurements for a dedicated unit-weight PPO diagnostic.

The adaptive reduction is observed in place. No extra collective, rollout
sampling, optimizer call, or change in the returned loss occurs here.
"""
from contextlib import contextmanager

import torch

import weighted_ppo as ppo


FIELDS=('global_kl','local_kl','below','above','clipped_low','clipped_high',
        'arm_shift','wrist_shift','grip_shift','scale_kl','arm_rms2','n','before','after')


@torch.inference_mode()
def ratio_counts(logp,old,adv,eps):
    assert logp.numel()==old.numel()==adv.numel()>0 and 0<eps<1
    ratio=(logp.flatten()-old.flatten()).exp()
    a=adv.flatten()
    lo,hi=ratio<1.-eps,ratio>1.+eps
    # Strictly raise the policy loss compared with the unclipped term.
    clipped=(-a*ratio.clamp(1.-eps,1.+eps))>(-a*ratio)
    torch._assert_async(torch.isfinite(ratio).all()&torch.isfinite(a).all(),'invalid ratios')
    torch._assert_async((~clipped|((lo&(a<0.))|(hi&(a>0.)))).all(),'unexpected clipping')
    return lo.sum(),hi.sum(),(lo&clipped).sum(),(hi&clipped).sum()


@torch.inference_mode()
def components(previous,current):
    a,s=previous
    b,t=current
    assert a.shape==b.shape==s.shape==t.shape and a.ndim==2 and a.shape[1]==8
    diff=(a-b).square()
    shifts=.5*diff/t.square()
    ratio=(s/t).square()
    scale=.5*(ratio-1.-ratio.log())
    return (shifts[:,:7].sum(1).mean(),shifts[:,6].mean(),shifts[:,7].mean(),
            scale.sum(1).mean(),diff[:,:7].mean())


class Observer:
    def __init__(self):
        self.values=[]
        self.rates=[]
        self.pending=None

    @contextmanager
    def observe(self):
        """Only install inside one isolated trainer process per rank."""
        original=ppo.adapt,ppo.terms,ppo.average
        adapt,terms,average=original
        assert not self.values and self.pending is None

        @torch.inference_mode()
        def adaptation(alg,kl,weights):
            assert self.pending is None and alg.desired_kl==.01 and alg.clip_param==.2
            assert alg.is_multi_gpu and alg.gpu_world_size==2
            assert len(weights)==kl.numel()
            torch._assert_async((weights==1.).all(),'expected unit loss weights')
            saved=[]
            def observe_average(v,w):
                assert not saved and v is kl and w is weights
                result=average(v,w)
                # The original all-reduce and division both update this scalar in place.
                saved.append((result.detach(),result.clone()))
                return result
            before=alg.learning_rate
            ppo.average=observe_average
            try:
                adapt(alg,kl,weights)
            finally:
                ppo.average=average
            self.pending,=saved
            self.rates.append((before,alg.learning_rate))

        def measure(alg,batch,logp,values,entropy,w):
            losses=terms(alg,batch,logp,values,entropy,w)
            assert self.pending is not None
            with torch.inference_mode():
                counts=ratio_counts(logp,batch.old_actions_log_prob,batch.advantages,alg.clip_param)
                losses_kl=components(batch.old_distribution_params,alg.actor.output_distribution_params)
                n=logp.new_tensor(logp.numel())
                self.values.append(torch.stack([*self.pending,*counts,*losses_kl,n]))
                self.pending=None
            return losses

        ppo.adapt,ppo.terms=adaptation,measure
        try:
            yield self
            assert self.pending is None and len(self.rates)==len(self.values)
        finally:
            ppo.adapt,ppo.terms,ppo.average=original

    def data(self):
        assert self.values and self.pending is None
        x=torch.stack(self.values).cpu().double()
        y=torch.tensor(self.rates,dtype=torch.float64)
        v=torch.cat([x,y],dim=1)
        assert v.shape==(len(self.values),len(FIELDS)) and torch.isfinite(v).all()
        return v


def measured(x):
    """Check the two rank-local logs jointly against the adaptive rule."""
    assert x.ndim==3 and x.shape[0]==2 and x.shape[2]==len(FIELDS)
    assert x.shape[1]>0 and x.shape[1]%20==0 and torch.isfinite(x).all()
    d={name:x[:,:,i] for i,name in enumerate(FIELDS)}
    for k in ('before','after','global_kl','n'):
        assert torch.equal(d[k][0],d[k][1])
    for k in ('below','above','clipped_low','clipped_high','n'):
        assert (d[k]>=0).all() and torch.equal(d[k],d[k].round())
    assert (d['n']==d['n'][0,0]).all() and d['n'][0,0]>0
    assert (d['below']+d['above']<=d['n']).all()
    assert (d['clipped_low']<=d['below']).all() and (d['clipped_high']<=d['above']).all()
    assert (d['wrist_shift']<=d['arm_shift']+1.e-7).all()
    assert all((d[k]>=-1.e-6).all() for k in ('local_kl','arm_shift','wrist_shift','grip_shift','scale_kl','arm_rms2'))
    expected=d['arm_shift']+d['grip_shift']+d['scale_kl']
    torch.testing.assert_close(d['local_kl'],expected,atol=3.e-6,rtol=2.e-5)
    global_kl=d['global_kl'][0]
    torch.testing.assert_close(d['local_kl'].float().mean(0).double(),global_kl,atol=0,rtol=0)
    before=d['before'][0]
    after=d['after'][0]
    assert torch.equal(after[:-1],before[1:])
    lower=global_kl.float()>.02
    raise_lr=(global_kl.float()>0.)&(global_kl.float()<.005)
    desired=torch.where(lower,(before/1.5).clamp_min(1.e-5),
                        torch.where(raise_lr,(1.5*before).clamp_max(.01),before))
    assert torch.equal(desired.float().double(),after)
    return d

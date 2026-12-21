"""Optional full-coverage PPO reduction for the pinned feedforward runner.

Keep the runner's collection, GAE, rollout advantage normalization, optimizer
and observation updates. A normalized rollout weight multiplies the per-step
loss after clipping. No clipping of sampling weights or minibatch denominator.
"""
import torch
import torch.distributed as dist


def average(value,weight):
    """Exactly one scalar per transition. Avoid an accidental [batch,batch] broadcast."""
    if weight.ndim!=1 or value.shape[0]!=len(weight) or value.numel()!=len(weight):
        raise ValueError('Expected one value and one rollout weight per transition')
    return (value.flatten()*weight).mean()


def terms(alg,batch,logp,values,entropy,w):
    ratio=(logp.flatten()-batch.old_actions_log_prob.flatten()).exp()
    eps=alg.clip_param
    adv=batch.advantages.flatten()
    surrogate=torch.maximum(-adv*ratio,-adv*ratio.clamp(1.-eps,1.+eps))
    assert values.shape==batch.returns.shape==batch.values.shape
    clipped=batch.values+(values-batch.values).clamp(-eps,eps)
    error=torch.maximum((values-batch.returns).square(),(clipped-batch.returns).square())
    return average(surrogate,w),average(error,w),-average(entropy,w)


@torch.inference_mode()
def adapt(alg,kl,w):
    measured=average(kl,w)
    if alg.is_multi_gpu:
        dist.all_reduce(measured)
        measured/=alg.gpu_world_size
    if alg.gpu_global_rank==0:
        if measured>2.*alg.desired_kl:
            alg.learning_rate=max(1.e-5,alg.learning_rate/1.5)
        elif 0.<measured<.5*alg.desired_kl:
            alg.learning_rate=min(.01,alg.learning_rate*1.5)
    if alg.is_multi_gpu:
        rate=torch.tensor(alg.learning_rate,device=alg.device)
        dist.broadcast(rate,src=0)
        alg.learning_rate=rate.item()
    for group in alg.optimizer.param_groups:
        group['lr']=alg.learning_rate


def validate(alg):
    supported=(not alg.rnd and not alg.symmetry and not alg.use_mixed_precision
               and not alg.actor.is_recurrent and not alg.critic.is_recurrent
               and not alg.normalize_advantage_per_mini_batch and alg.use_clipped_value_loss
               and alg.schedule=='adaptive' and alg.desired_kl is not None and alg.desired_kl>0
               and alg.num_learning_epochs==5 and alg.num_mini_batches==4)
    if not supported:
        raise ValueError('Expected the pinned NIST feedforward PPO configuration')


def update(alg):
    validate(alg)
    s=alg.storage
    totals=[0.,0.,0.]
    calls=0
    for b in s.mini_batch_generator(alg.num_mini_batches,alg.num_learning_epochs):
        w=b.loss_weight
        assert len(w)==b.observations.batch_size[0] and not w.requires_grad
        alg.actor(b.observations,masks=b.masks,hidden_state=b.hidden_states[0],stochastic_output=True)
        logp=alg.actor.get_output_log_prob(b.actions)
        values=alg.critic(b.observations,masks=b.masks,hidden_state=b.hidden_states[1])
        with torch.inference_mode():
            kl=alg.actor.get_kl_divergence(b.old_distribution_params,alg.actor.output_distribution_params)
            adapt(alg,kl,w)
        policy,value,entropy=terms(alg,b,logp,values,alg.actor.output_entropy,w)
        loss=policy+alg.value_loss_coef*value+alg.entropy_coef*entropy
        torch._assert_async(torch.isfinite(loss),'nonfinite weighted loss')
        alg.optimizer.zero_grad()
        loss.backward()
        if alg.is_multi_gpu:
            alg.reduce_parameters()
        for module in (alg.actor,alg.critic):
            torch.nn.utils.clip_grad_norm_(module.parameters(),alg.max_grad_norm)
        alg.optimizer.step()
        for i,x in enumerate((value,policy,entropy)):
            totals[i]+=x.item()
        calls+=1
    assert calls==alg.num_learning_epochs*alg.num_mini_batches
    obs=s.observations.flatten(0,1)
    alg.actor.update_normalization(obs)
    alg.critic.update_normalization(obs)
    losses={key:x/calls for key,x in zip(('value','surrogate','entropy'),totals,strict=True)}
    stats={'Optimizer/learning_rate':alg.learning_rate,'Model/mean_policy_std':alg.actor.output_std.mean().item()}
    s.clear()
    return losses,stats

"""Score the rank-local catalog once, then modify only the reset proposal."""
import os
from run_event import event
from pathlib import Path
import torch
from adaptive_reset import high_risk,mix,record
from state_risk import Risk,digest,load,check_disjoint


def probe(env,acc,net,features=None):
    n=env.num_envs
    sampler=acc._sampler
    original=acc.sampled_slots.clone()
    reset=sampler.reset
    before=acc.monitor_success_rate.clone()
    def force(ids):
        # Mark prior slots unassigned so probes never register as outcomes.
        acc.sampled_slots.fill_(-1)
        sampler.reset=lambda **kw: reset(state_ids=ids,**kw)
        try:
            env.reset()
        finally:
            sampler.reset=reset
        if not torch.equal(ids,acc.sampled_slots):
            raise RuntimeError('incorrect forced reset')
    parts=[]
    for chunk in torch.arange(len(acc.state_cell_indices),device=env.device).split(n):
        force(chunk[torch.arange(n,device=env.device)%len(chunk)])
        obs=env.get_observations()
        cloud=obs['perception'].reshape(n,768,3)[:,::16].flatten(1)
        x=torch.cat((obs['policy'],cloud),1)
        parts.append(net(x[:len(chunk)]).softmax(1)[:,1])
        if features is not None:
            features.append(x[:len(chunk)].detach().float().cpu().clone())
    force(original)
    torch.testing.assert_close(before,acc.monitor_success_rate,equal_nan=True,rtol=0,atol=0)
    return torch.cat(parts)


def attach(acc,tasks,high,view):
    sampler=acc._sampler
    score,=sampler._scores
    base_score=score.score
    reset=sampler.reset
    ratios=torch.empty_like(high)
    acc.episode_ratio=torch.ones_like(acc.sampled_slots,dtype=high.dtype)
    def guided(metrics,out):
        base_score(metrics,out)
        base=view(out)
        q,w=mix(base,tasks,high)
        ratios.copy_(w)
        base.copy_(q)
    def sample(*,env_ids):
        result=reset(env_ids=env_ids)
        record(acc.episode_ratio,sampler.state_ids.torch,env_ids,ratios)
        return result
    score.score=guided
    sampler.reset=sample


@torch.no_grad()
def enable(env,prefix,checkpoint,mode,*,catalog_seed=None):
    import warp as wp
    from priority import PriorityScore, BalancedVariantScore
    if mode not in ('guided','control','split','tree'):
        raise ValueError(mode)
    raw=env.unwrapped
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    sampler=acc._sampler
    score,=sampler._scores
    expected=PriorityScore if os.getenv('NIST_RJ40')=='1' else BalancedVariantScore
    if (type(score) is not expected or sampler.cfg.uniform_weight!=0
        or score.cfg.num_variants!=5 or score.cfg.num_labels!=7
        or sampler._group_size!=len(acc.state_cell_indices) or score.cfg.weight<=0):
        raise ValueError('expected the selected five-task score and one global catalog')
    print('SAMPLER',raw.cfg.seed,type(score).__name__,score.cfg.num_variants,score.cfg.num_labels,flush=True)
    prefix=Path(prefix)
    root=prefix.parent.parent
    data=load(prefix.with_suffix('.pt'))
    if data['summary']['sha']!=digest(Path(checkpoint)):
        raise ValueError('classifier and initial policy mismatch')
    bank=dict(info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets),
              cells=acc.state_cell_indices,state=acc.state_data)
    target=None
    if folder:=os.getenv('NIST_TARGET_DIR'):
        if type(score) is not BalancedVariantScore or len(acc.state_cell_indices)!=8192:
            raise ValueError('Target arms use rank-local five-task catalogs')
        from target_training import TargetTraining
        if catalog_seed is not None:
            assert os.getenv('NIST_EXTEND_LOCK') and os.getenv('NIST_LIGHT_OFFSET')=='1000'
        target=TargetTraining(env,bank,root,folder,mode,catalog_seed=catalog_seed)
    catalogs=[prefix.with_name(prefix.name+'-'+k)/'bank.pt' for k in ('train','valid','diag')]
    catalogs.extend(prefix.with_name(name)/'bank.pt' for name in data['summary'].get('extra_train',[]))
    if [digest(ref) for ref in catalogs]!=data['summary']['banks']:
        raise ValueError('Risk catalog digest mismatch')
    for ref in [root/'eval7341/five7341.pt',root/'validation8741/bank.pt',*catalogs]:
        check_disjoint(bank,load(ref))
    from risk_bands import BANDS
    method=os.getenv('NIST_SEARCH')
    features=[] if method in BANDS else None
    rng=sampler._rng.numpy().copy()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        net=Risk().to(env.device)
        net.load_state_dict(data['model'])
        scores=probe(env,acc,net.eval(),features)
    band_info=None
    if features is not None:
        assert target is not None and mode=='control' and os.getenv('NIST_LIGHT')=='1'
        from risk_bands import prepare
        band_info=prepare(prefix.parent,data['summary'],features,acc.state_cell_indices.cpu(),
                          method,digest(target.path),raw.cfg.seed)
    if not (rng==sampler._rng.numpy()).all():
        raise RuntimeError('forced slot consumed sampler RNG')
    tasks,high=high_risk(acc.state_cell_indices,scores)
    print('RISK_START',mode,raw.cfg.seed,digest(prefix.with_suffix('.pt')),
          len(high),scores.mean().item(),scores.max().item(),flush=True)
    # The old adaptive comparisons keep the initial assignments. Target arms
    # draw the first batch explicitly, before any training action is taken.
    acc.risk_support=high>0
    if mode in ('split','tree'):
        acc.recursive_split=mode=='tree'
        acc.split_net=net.eval()
        acc.episode_ratio=torch.ones_like(acc.sampled_slots,dtype=torch.float32)
    combined=os.getenv('NIST_COMBINED')=='1'
    light=os.getenv('NIST_LIGHT')=='1'
    if light:
        assert not combined and target is not None and mode in ('control','tree')
        if mode=='control':
            acc.episode_ratio=torch.ones_like(acc.sampled_slots,dtype=torch.float32)
    combined_scores=model_digest=None
    branch=os.getenv('NIST_BRANCH_CAUSE')
    if combined and (not branch or mode!='tree' or target is None):
        raise ValueError('The combined proposal requires explicit target tree settings')
    if branch:
        if mode!='tree' or target is None:
            raise ValueError('Safety-only ranking is reserved for the target recursive arm')
        from cause_risk import network
        path=Path(branch).resolve(strict=True)
        name='StableEqual20.pt' if combined or light else 'StableCause20.pt'
        assert path==prefix.with_name(name).resolve(strict=True)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            acc.split_net=network(path,data['summary'],env.device)
            if combined or light:
                assert load(path)['summary']['sampling']['k']==63
            if combined:
                model_digest=digest(path)
                combined_scores=probe(env,acc,acc.split_net)
                if not (rng==sampler._rng.numpy()).all():
                    raise RuntimeError('Joint probe consumed sampler RNG')
        assert acc.split_net.layers[-1].out_features==3
        event('CAUSE_START',raw.cfg.seed,digest(path),'safety',flush=True)
    elif target is not None and mode=='tree' and (light or raw.cfg.seed in (66,67)):
        raise ValueError('This production comparison requires NIST_BRANCH_CAUSE')
    if target is not None:
        target.start(scores,high,combined_scores=combined_scores,model_digest=model_digest,band_info=band_info)
    elif mode=='guided':
        attach(acc,tasks,high,wp.to_torch)

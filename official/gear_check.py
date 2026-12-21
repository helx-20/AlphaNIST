"""One-step force checks on the most repeated gear failures with matched reset labels."""
import hashlib
import torch


def groups(reference, n, seed):
    r=reference['rows']
    cells=reference['bank']['cells']
    ids,counts=r['slot'][r['cell']%5==0].unique(return_counts=True)
    focus=ids[counts.argsort(descending=True)[:2]]
    assert len(focus)==2 and n%4==0
    generator=torch.Generator().manual_seed(seed)
    assignments=[]
    meta=[]
    for idx in focus:
        others=torch.where((cells==cells[idx]) & ~torch.isin(torch.arange(len(cells)),focus))[0]
        assert len(others)
        peer=others[torch.randperm(len(others),generator=generator).repeat(1+n//4//len(others))[:n//4]]
        use=r['slot']==idx
        meta.append(dict(slot=int(idx),tag=reference['bank']['info']['tags'][int(cells[idx])//5],
                         distinct_peers=len(peer.unique()),failures=int(use.sum()),
                         first_step=int((r['length'][use]==1).sum()),
                         contact=int(r['flags'][use,2].sum())))
        assignments.extend((idx.repeat(n//4),peer))
    order=torch.randperm(n,generator=generator)
    return torch.cat(assignments)[order],order//(n//4),meta


def check(clone, actor, reference, step, seed):
    env=clone.env
    n=env.num_envs
    slots,g,summary=groups(reference,n,seed)
    slots=slots.to(env.device)
    acc=clone.acc
    cfg=clone.raw.termination_manager.get_term_cfg('assembly_contact_force')
    normal=cfg.func
    threshold=cfg.params['threshold']
    assert threshold==50.
    result=dict(threshold=threshold,seed=seed,groups=summary,conditions={})
    observed=[]
    def record(raw,**kw):
        f=raw.scene.sensors[kw['sensor_cfg'].name].data.force_matrix_w.torch
        value=f.norm(dim=-1).flatten(1).amax(1)
        triggered=normal(raw,**kw)
        assert torch.equal(triggered,value>kw['threshold'])
        observed.append(value.cpu())
        return triggered
    clone.restore(torch.ones_like(clone.lanes,dtype=torch.bool))
    for mode in ('policy','arm_zero','all_zero_open','arm_zero_closed'):
        acc.sampled_slots.fill_(-1)
        reset=acc._sampler.reset
        acc._sampler.reset=lambda **kw: reset(state_ids=slots,**kw)
        try:
            obs,_=env.reset()
        finally:
            acc._sampler.reset=reset
        assert torch.equal(acc.sampled_slots,slots) and (clone.raw.episode_length_buf==0).all()
        assert torch.equal(clone.orig_mu,clone.mu) and torch.equal(clone.orig_friction,clone.friction)
        hash_obj=hashlib.sha256()
        for k in sorted(obs.keys()):
            hash_obj.update(obs[k].contiguous().cpu().numpy().tobytes())
        if mode=='policy':
            result['obs_sha']=hash_obj.hexdigest()
        assert result['obs_sha']==hash_obj.hexdigest()
        torch.manual_seed(seed+1)
        a=actor(obs,stochastic_output=True).clone()
        if mode!='policy':
            a[:,:7]=0.
        if mode=='all_zero_open':
            a[:,7]=0.
        if mode=='arm_zero_closed':
            a[:,7]=-1.
        cfg.func=record
        try:
            _,_,flags=step(env,a)
        finally:
            cfg.func=normal
        force,=observed
        observed.clear()
        flags=flags.cpu()
        assert torch.equal(flags[:,2],force>threshold)
        rows=[]
        for j in range(4):
            use=(g==j)&~flags[:,0]
            rows.append(dict(valid=int(use.sum()),excluded=int(((g==j)&flags[:,0]).sum()),
                             flag_counts=flags[use].sum(0).tolist(),
                             force_p10_p50_p90_N=force[use].quantile(torch.tensor([.1,.5,.9])).tolist()))
        result['conditions'][mode]=rows
    return result

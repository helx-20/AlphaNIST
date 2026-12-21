"""Compare failure coverage of three sampling rules with the same frozen policy."""
import hashlib
import torch
from fork_panel import outcomes
from split_plan import plan as once, transfer as single_transfer
from tree_split import plan as recursive, transfer as multi_transfer
from tree_slots import SlotAudit

MODES=('control','split','tree')


def digest(arrays):
    h=hashlib.sha256()
    for x in arrays:
        h.update(x.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def begin(clone,seed,requested):
    env,acc=clone.env,clone.acc
    clone.restore(torch.ones_like(clone.lanes,dtype=torch.bool))
    # The simulator credits outcomes through the separate monitor. Restore its
    # empty ring and clear assignments before any reset can earn credit.
    monitor=acc.success_monitor
    for v in (monitor._outcome_buf,monitor.success_size,monitor.success_pointer,monitor.success_rate):
        v.zero_()
    assert acc.monitor_success_rate.data_ptr()==monitor.success_rate.data_ptr()
    acc.sampled_slots.fill_(-1)
    sampler=acc._sampler
    reset=sampler.reset
    torch.manual_seed(seed+21000)
    sampler.reseed(seed+22000)
    if requested is not None:
        sampler.reset=lambda **kw: reset(state_ids=requested,**kw)
    try:
        obs,_=env.reset()
    finally:
        sampler.reset=reset
    assert not monitor.success_size.any() and not monitor.success_rate.any()
    assert not sampler.episode_counts.torch.any()
    assert not clone.raw.episode_length_buf.any()
    if requested is not None:
        assert torch.equal(acc.sampled_slots,requested)
    assert torch.equal(clone.orig_mu,clone.mu) and torch.equal(clone.orig_friction,clone.friction)
    assert torch.equal(acc.state_cell_indices[acc.sampled_slots],acc.sampled_cells)
    # All arms, including the first, now use the same reset and action streams.
    sampler.reseed(seed+23000)
    torch.manual_seed(seed+24000)
    signature=digest([acc.sampled_slots,clone.mu,clone.friction]+[obs[k] for k in sorted(obs.keys())])
    return obs,signature


def run_arm(clone,actor,net,step,cool,seed,mode,obs,ticks):
    env,acc=clone.env,clone.acc
    n,device=env.num_envs,env.device
    lanes=torch.arange(n,device=device)
    weight=torch.ones(n,device=device)
    root=lanes.clone()
    gen=torch.Generator(device=device).manual_seed(seed+25000)
    age_buf=clone.raw.episode_length_buf
    counters=SlotAudit(acc.state_cell_indices,acc.state_tag_names)
    counts=[]
    records=[]
    decisions=copies=repeats=0
    assert ticks%320==0
    block=torch.empty((320,n,5),device=device,dtype=torch.int32)
    for t in range(ticks):
        if t and t%32==0 and mode!='control':
            cloud=obs['perception'].reshape(n,768,3)[:,::16].flatten(1)
            score=net(torch.cat((obs['policy'],cloud),1)).softmax(1)[:,1]
            before=weight.double().sum()
            task=acc.sampled_cells%5
            if mode=='split':
                s,d,k=once(task,age_buf,weight,score,gen)
                decisions+=len(s)
                if len(d):
                    clone.copy(s,d,obs)
                    single_transfer(weight,root,s,d,k)
            else:
                p=recursive(task,age_buf,weight,score,gen)
                decisions+=len(p.src)
                d=p.dst
                if len(d):
                    repeats+=int((weight[p.src]<1).sum())
                    clone.copy(p.src[p.owner],d,obs)
                    multi_transfer(weight,root,p)
            copies+=len(d)
            torch._assert_async(before==weight.double().sum(),'weight drift')
        slots=acc.sampled_slots.clone()
        task=acc.sampled_cells.long()%5
        age=age_buf.clone()
        sent=actor(obs,stochastic_output=True)
        obs,done,flags=step(env,sent)
        fault,bad=outcomes(flags)
        torch._assert_async(~fault.any(),'solver fault in paired diagnostic')
        failed=done & bad
        safety=flags[:,1:4].any(1)
        counters.add(slots,task,weight,age,done,failed,safety,flags[:,2])
        block[t%320]=torch.stack((root,slots,age+1,(weight*16).long(),done.long()+failed.long()),1)
        clone.restore(done)
        weight.masked_fill_(done,1.)
        root=torch.where(done,n*(t+1)+lanes,root)
        if (t+1)%320==0:
            at,lane=torch.where(block[:,:,4]>0)
            rows=torch.cat(((at+t+2-320)[:,None],lane[:,None],block[at,lane]),1)
            records.append(rows.int().cpu())
            counts.append(counters.counts.cpu().clone().view(3,len(counters.cells),-1))
            print('HARVEST',mode,t+1,len(rows),int((rows[:,-1]==2).sum()),copies,flush=True)
        if (t+1)%64==0:
            cool()
    return dict(decisions=decisions,copies=copies,repeat_events=repeats,records=torch.cat(records),
                cumulative=torch.stack(counts),slot_totals=counters.data())


def compare(clone,actor,net,step,cool,folder,reference,cfg):
    assert cfg['factor']==0 and cfg['n']==2560 and cfg['horizon']==350
    assert cfg['matching_material_rows']==cfg['reference_rows']>0
    assert cfg['reference_panel']==reference
    ticks=960
    cfg={k:v for k,v in cfg.items() if k not in ('warmup','ticks','copies','fresh')}
    cfg.update(warmup=0,ticks=ticks,reset_seed=cfg['seed']+23000,actor_seed=cfg['seed']+24000)
    start=None
    signature=None
    for mode in MODES:
        path=folder/(mode+'.pt')
        if path.exists():
            d=torch.load(path,map_location='cpu',weights_only=True)
            assert d['cfg']==cfg and d['mode']==mode and d['ticks']==ticks
            if start is None:
                start=d['starts'].to(clone.env.device)
                signature=d['signature']
            else:
                assert torch.equal(start.cpu(),d['starts']) and signature==d['signature']
            continue
        cool()
        obs,sig=begin(clone,cfg['seed'],start)
        if start is None:
            start=clone.acc.sampled_slots.clone()
            signature=sig
        assert sig==signature
        print('HARVEST_START',mode,sig,flush=True)
        result=run_arm(clone,actor,net,step,cool,cfg['seed'],mode,obs,ticks)
        with path.open('xb') as f:
            torch.save(dict(cfg=cfg,mode=mode,ticks=ticks,signature=sig,starts=start.cpu(),**result),f)
    print('HARVEST_COMPLETE',ticks,signature,flush=True)

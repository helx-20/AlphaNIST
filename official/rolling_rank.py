"""Score multiple frozen classifiers on one unmodified stream of target starts."""
import torch
from frozen_harvest import begin
from target_calibration import selection,PER_TASK
from target_reset import TestStarts
from fork_panel import outcomes

SCORES=('binary','safety','equal')
COLUMNS=('ticket','slot','age','done','failure','unsafe',*SCORES)


def catalog_scores(env,acc,nets):
    """Use the training probe once, all models see each identical reset input."""
    from risk_start import probe
    from adaptive_reset import high_risk
    assert tuple(nets)==SCORES
    parts={k:[] for k in SCORES}
    def record(x):
        logits=nets['binary'](x)
        parts['binary'].append(logits.softmax(1)[:,1])
        for key in ('safety','equal'):
            parts[key].append(nets[key](x).softmax(1)[:,1])
        return logits
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if acc.sampled_slots.is_cuda else []):
        reference=probe(env,acc,record)
    scores={k:torch.cat(v) for k,v in parts.items()}
    assert torch.equal(reference,scores['binary'])
    assert all(s.shape==acc.state_cell_indices.shape for s in scores.values())
    high={k:high_risk(acc.state_cell_indices,s)[1].cpu() for k,s in scores.items()}
    return dict(scores={k:s.cpu() for k,s in scores.items()},high=high)


def collect(clone,actor,nets,step,cool,seed,horizon,k):
    """Follow an outcome-independent cohort to closure, with no copies or action selection."""
    env,acc=clone.env,clone.acc
    n=env.num_envs
    assert tuple(nets)==SCORES
    base=TestStarts(acc.state_cell_indices,seed+27000)
    tape=base.draw(65536)
    wanted=selection(base.task[tape],k)
    stop=len(wanted)
    sampler=TestStarts(acc.state_cell_indices,seed+27000)
    ticket=torch.zeros(n,device=env.device,dtype=torch.long)
    reset=sampler.attach(acc,ticket)
    rows=[]
    end=None
    try:
        obs,signature=begin(clone,seed,None)
        assert torch.equal(acc.sampled_slots.long(),tape[:n])
        for t in range(8192):
            slot=acc.sampled_slots.clone()
            start=ticket.clone()
            torch._assert_async((slot==tape[start]).all(),'wrong slot for ticket')
            age=clone.raw.episode_length_buf.clone()
            cloud=obs['perception'].reshape(n,768,3)[:,::16].flatten(1)
            x=torch.cat((obs['policy'],cloud),1)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if x.is_cuda else []):
                scores=[net(x).softmax(1)[:,1] for net in nets.values()]
            obs,done,flags=step(env,actor(obs,stochastic_output=True))
            fault,bad=outcomes(flags)
            torch._assert_async(~fault.any(),'solver fault in ranking cohort')
            unsafe=done&flags[:,1:4].any(1)
            rows.append(torch.stack((start,slot,age,done,bad&done,unsafe,*scores),1).float())
            clone.restore(done)
            if sampler.total>=stop and end is None:
                end=t+1+horizon
            if (t+1)%320==0:
                print('RANK_STEP',t+1,sampler.total,stop,flush=True)
            if (t+1)%64==0:
                cool()
            if t+1==end:
                assert (ticket>=stop).all()
                break
        else:
            raise RuntimeError('unfinished ranking cohort')
    finally:
        acc._sampler.reset=reset
    assert sampler.total<=len(tape)<2**24
    assert torch.equal(torch.bincount(tape[:sampler.total],minlength=len(sampler.counts)),sampler.counts)
    return dict(rows=torch.stack(rows).cpu(),signature=signature,tape=tape[:sampler.total].cpu(),
                wanted=wanted.cpu(),cells=acc.state_cell_indices.cpu(),columns=list(COLUMNS))


def run(clone,actor,nets,step,cool,folder,cfg,digests):
    assert cfg['factor']==0 and cfg['horizon']==350 and cfg['n']==2560
    assert cfg['matching_material_rows']==cfg['reference_rows']>0
    path=folder/'rank.pt'
    if path.exists():
        raise FileExistsError(path)
    cfg={k:v for k,v in cfg.items() if k not in ('fresh','copies','ticks','sensitivity_slots','warmup')}
    cfg.update(source_sampler='test_distribution',per_task=PER_TASK,score_sha=digests,
               actor_seed=cfg['seed']+24000,draw_seed=cfg['seed']+27000)
    cool()
    catalog=catalog_scores(clone.env,clone.acc,nets)
    print('RANK_CATALOG',{k:int((v>0).sum()) for k,v in catalog['high'].items()},flush=True)
    cool()
    data=collect(clone,actor,nets,step,cool,cfg['seed'],cfg['horizon'],PER_TASK)
    with path.open('xb') as f:
        torch.save(dict(cfg=cfg,catalog=catalog,**data),f)
    print('RANK_DONE',tuple(data['rows'].shape),data['signature'],flush=True)

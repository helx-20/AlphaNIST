"""Frozen pre-training check of the actual continuations requested by a risk rank."""
import torch
from frozen_harvest import begin
from target_reset import TestStarts
from tree_split import plan

ARMS=('uniform','safety','equal')
WARM=352
PERIOD=8
ROUNDS=96
PER_TASK=20
COPIES=2


def choose(task,age,scores,gen,count):
    """Draw without replacement among requested copies, versus same-time active lanes."""
    assert tuple(scores)==ARMS[1:]
    sources={}
    fans={}
    for name,score in scores.items():
        p=plan(task,age,torch.ones_like(score),score,gen)
        sources[name]=p.src[p.owner]
        fans[name]=torch.zeros_like(age)
        fans[name][p.src]=p.fan.to(age.dtype)
    selected=[]
    tiers=[]
    sizes=[]
    for t in range(5):
        pool=[torch.where((task==t)&(age>0))[0]]
        pool.extend(v[task[v]==t] for v in sources.values())
        assert len(pool[1])==len(pool[2]) and min(map(len,pool))>=count
        picks=[p[torch.randperm(len(p),device=task.device,generator=gen)[:count]] for p in pool]
        assert all((task[ix]==t).all() and (age[ix]>0).all() for ix in picks)
        selected.extend(picks)
        tiers.extend([torch.ones_like(age[picks[0]]),fans['safety'][picks[1]],fans['equal'][picks[2]]])
        sizes.append(list(map(len,pool)))
    return torch.cat(selected),torch.cat(tiers),sizes


def gather(clone,actor,nets,step,cool,seed):
    env,acc=clone.env,clone.acc
    n=env.num_envs
    sampler=TestStarts(acc.state_cell_indices,seed+27000)
    tickets=torch.arange(n,device=env.device)
    reset=sampler.attach(acc,tickets)
    gen=torch.Generator(device=env.device).manual_seed(seed+44000)
    parts=[]
    sizes=[]
    try:
        obs,signature=begin(clone,seed,None)
        for tick in range(WARM+PERIOD*ROUNDS):
            if tick>=WARM and tick%PERIOD==0:
                cloud=obs['perception'].reshape(n,768,3)[:,::16].flatten(1)
                x=torch.cat((obs['policy'],cloud),1)
                scores={k:net(x).softmax(1)[:,1] for k,net in nets.items()}
                ids,fan,counts=choose(acc.sampled_cells%5,clone.raw.episode_length_buf,scores,gen,PER_TASK)
                f={k:v[ids] for k,v in clone.buffers().items()}
                f.update({'obs_'+k:v[ids] for k,v in obs.items()})
                f.update(state=clone.state(clone.lanes)[ids],source=ids,ticket=tickets[ids],
                         tick=torch.full_like(ids,tick),fan=fan,
                         scores=torch.stack(list(scores.values()),1)[ids])
                parts.append(f)
                sizes.append(counts)
            obs,done,flags=step(env,actor(obs,stochastic_output=True))
            torch._assert_async(~flags[:,0].any(),'source stream solver fault')
            clone.restore(done)
            if (tick+1)%320==0:
                print('GATE_GATHER',tick+1,len(parts),flush=True)
            if (tick+1)%64==0:
                cool()
    finally:
        acc._sampler.reset=reset
    assert len(parts)==len(sizes)==ROUNDS
    return {k:torch.cat([p[k] for p in parts]) for k in parts[0]},torch.tensor(sizes),signature


def replay(clone,actor,states,step,cool,seed,horizon):
    env=clone.env
    n,device=env.num_envs,env.device
    m=len(states['age'])
    total=m*COPIES
    live=torch.full((n,),-1,device=device,dtype=torch.long)
    start=torch.full((total,),-1,device=device,dtype=torch.long)
    lanes=torch.empty_like(start)
    length=torch.zeros_like(start)
    error=torch.full((total,),-1.,device=device)
    flags=torch.zeros(total,6,dtype=torch.bool,device=device)
    spread=torch.zeros(m,device=device)
    gen=torch.Generator(device=device).manual_seed(seed+48000)
    # Randomize sources across all arms and assign both copies at the same tick.
    order=torch.randperm(m,device=device,generator=gen)
    obs=env.get_observations()
    torch.manual_seed(seed+46000)
    cursor=0
    for tick in range(20000):
        ix=None
        if tick%8==0:
            free=torch.where(live<0)[0]
            if cursor==m and len(free)==n:
                break
            size=min(len(free)//COPIES,m-cursor)
            if size:
                ids=free[torch.randperm(len(free),generator=gen,device=device)[:size*COPIES]]
                ix=order[cursor:cursor+size]
                jobs=(ix[:,None]*COPIES+torch.arange(COPIES,device=device)[None]).flatten()
                src=ix.repeat_interleave(COPIES)
                x={k:v[src] for k,v in states.items()}
                error[jobs]=clone.insert(x,ids,obs,live>=0)
                assert (start[jobs]==-1).all()
                start[jobs]=tick
                lanes[jobs]=ids
                live[ids]=jobs
                cursor+=size
            if tick%320==0:
                print('GATE_REPLAY',tick,cursor,m,int((length>0).sum()),flush=True)
        action=actor(obs,stochastic_output=True)
        if ix is not None:
            spread[ix]=action[ids].view(-1,COPIES,8).std(1).square().sum(1)
        obs,done,f=step(env,action)
        torch._assert_async(~f[:,0].any(),'replay solver fault')
        end=torch.where((live>=0)&done)[0]
        j=live[end]
        length[j]=tick+1-start[j]
        flags[j]=f[end]
        live[end]=-1
        clone.restore(done)
        if (tick+1)%64==0:
            cool()
    else:
        raise RuntimeError('Replay not fully followed')
    assert (live<0).all() and (start>=0).all() and (length>0).all() and (spread>0).all()
    assert (length.view(m,-1)+states['age'][:,None]<=horizon).all()
    return dict(ticks=tick,start=start.view(m,-1).cpu(),lane=lanes.view(m,-1).cpu(),
                length=length.view(m,-1).cpu(),flags=flags.view(m,COPIES,6).cpu(),
                spread=spread.cpu(),error=error.view(m,-1).cpu())


def run(clone,actor,nets,step,cool,folder,cfg,digests):
    assert cfg['factor']==0 and cfg['horizon']==350 and cfg['n']==2560
    assert cfg['matching_material_rows']==cfg['reference_rows']>0
    assert tuple(nets)==ARMS[1:]
    seed=cfg['seed']+300000
    cfg={k:v for k,v in cfg.items() if k not in ('warmup','ticks','copies','fresh','sensitivity_slots')}
    cfg.update(warmup=WARM,period=PERIOD,rounds=ROUNDS,count=PER_TASK,copies=COPIES,
               run_seed=seed,arms=list(ARMS),score_sha=digests,source_sampler='test_distribution',
               actor_seed=seed+24000,draw_seed=seed+27000,replay_seed=seed+46000)
    path=folder/'gate.pt'
    bank=folder/'sources.pt'
    if path.exists():
        raise FileExistsError(path)
    if bank.exists():
        saved=torch.load(bank,map_location='cpu',weights_only=True)
        assert saved['cfg']==cfg
        states={k:v.to(clone.env.device) for k,v in saved['states'].items()}
        sizes=saved['pool']
        sig=saved['signature']
        del saved
    else:
        cool()
        states,sizes,sig=gather(clone,actor,nets,step,cool,seed)
        with bank.open('xb') as stream:
            torch.save(dict(cfg=cfg,pool=sizes,signature=sig,
                            states={k:v.cpu() for k,v in states.items()}),stream)
    print('GATE_SOURCES',len(states['age']),sig,flush=True)
    cool()
    results=replay(clone,actor,states,step,cool,seed,cfg['horizon'])
    meta={k:states[k].cpu() for k in ('age','source','ticket','slot','cell','scores','tick','fan')}
    with path.open('xb') as stream:
        torch.save(dict(cfg=cfg,signature=sig,pool=sizes,meta=meta,**results),stream)
    print('GATE_DONE',results['ticks'],len(states['age']),flush=True)

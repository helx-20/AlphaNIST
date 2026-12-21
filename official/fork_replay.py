"""Occupy freed lanes in groups of 32, and test the original lane separately."""
import torch
from guard import execute


def same_lane(clone, actor, cap, states, step, cool, seed):
    """One original-action replay per source, at its original world origin."""
    env = clone.env
    n,device = env.num_envs,env.device
    torch.manual_seed(seed)
    jobs = [[] for _ in range(n)]
    for i in torch.where(~states['control'])[0].tolist():
        jobs[int(states['lane'][i])].append(i)
    groups = []
    for j in range(max(map(len,jobs))):
        groups.append([q[j] for q in jobs if len(q)>j])
    obs = env.get_observations()
    parts=[]
    total=0
    for group in groups:
        ix=torch.tensor(group,device=device)
        x={k:v[ix] for k,v in states.items()}
        ids = x['lane']
        err = clone.insert(x,ids,obs,torch.zeros(n,dtype=torch.bool,device=device))
        seen = torch.zeros_like(ids)
        outcome = torch.zeros(len(ids),6,dtype=torch.bool,device=device)
        for j in range(int(x['lead'].max())):
            total+=1
            a=execute(actor(obs,stochastic_output=True),cap)
            active=(seen==0) & (x['lead']>j)
            a[ids]=torch.where(active[:,None],x['tape'][:,j],a[ids])
            obs,done,flags=step(env,a)
            closed=active & done[ids]
            seen.masked_fill_(closed,j+1)
            outcome |= closed[:,None] & flags[ids]
            if total%64==0:
                cool()
        parts.append(dict(indices=ix,length=seen,flags=outcome,initial_error=err))
    clone.restore(torch.ones(n,dtype=torch.bool,device=device))
    return {k:torch.cat([z[k] for z in parts]).cpu() for k in parts[0]}


def rolling(clone, actor, cap, states, step, cool, seed, horizon, interval=16):
    """One random stream across all launches. Every assigned trial ends once."""
    env = clone.env
    n,device = env.num_envs,env.device
    copies,fresh = 32,30
    m=len(states['id'])
    total=m*copies
    current=torch.full((n,),-1,dtype=torch.long,device=device)
    allocated=torch.empty(total,dtype=torch.long,device=device)
    start=torch.full_like(allocated,-1)
    length=torch.zeros_like(allocated)
    error=torch.full((total,),-1.,device=device)
    spread=torch.zeros(m,device=device)
    flags=torch.zeros(total,6,dtype=torch.bool,device=device)
    path_error=torch.full((m,2,20),-1.,device=device)
    gen=torch.Generator(device=device).manual_seed(seed+1)
    # Long possible suffixes first to avoid a tail of mostly idle lanes.
    order=states['age'].argsort(stable=True)
    obs=env.get_observations()
    torch.manual_seed(seed)
    cursor=0
    tick=0
    while True:
        lanes=None
        if tick%interval==0:
            free=torch.where(current<0)[0]
            if cursor==m and len(free)==n:
                break
            size=min(len(free)//copies, m-cursor)
            if size:
                lanes=free[torch.randperm(len(free),generator=gen,device=device)[:size*copies]]
                ix=order[cursor:cursor+size]
                flat=(ix[:,None]*copies+torch.arange(copies,device=device)[None]).flatten()
                x={k:v[ix].repeat_interleave(copies,dim=0) for k,v in states.items()}
                error[flat]=clone.insert(x,lanes,obs,current>=0)
                assert (start[flat]==-1).all()
                start[flat]=tick
                allocated[flat]=lanes
                current[lanes]=flat
                cursor+=size
                if cursor==m:
                    last=tick
            if tick%128==0:
                print('ROLL', tick,cursor,m,int((length>0).sum()),total,flush=True)
        a=execute(actor(obs,stochastic_output=True),cap)
        if lanes is not None:
            spread[ix]=(a[lanes].view(-1,copies,8)[:,:fresh].std(1)**2).sum(1)
        replay=torch.where((current>=0) & (current%copies>=fresh))[0]
        idx=current[replay]//copies
        j=tick-start[current[replay]]
        use=(~states['control'][idx]) & (j<states['lead'][idx])
        check=replay[use]
        if len(check):
            ii=idx[use]
            jj=j[use]
            path_error[ii,current[check]%copies-fresh,jj]=(clone.state(check)-states['path'][ii,jj]).abs().amax(1)
            a[check]=states['tape'][ii,jj]
        obs,done,y=step(env,a)
        tick+=1
        ended=torch.where((current>=0) & done)[0]
        records=current[ended]
        length[records]=tick-start[records]
        flags[records]=y[ended]
        current[ended]=-1
        clone.restore(done)
        if tick%64==0:
            cool()
        if cursor==m and tick>last+horizon+interval:
            raise RuntimeError('Replay has an unterminated lane')
    assert (current<0).all() and (start>=0).all() and (length>0).all() and (spread>0).all()
    assert (start+length<=tick).all() and (length.view(m,copies)+states['age'][:,None]<=horizon).all()
    return dict(seed=seed,ticks=tick,interval=interval,spread=spread.cpu(),
                lanes=allocated.view(m,copies).cpu(),start=start.view(m,copies).cpu(),
                length=length.view(m,copies).cpu(),flags=flags.view(m,copies,6).cpu(),
                initial_error=error.view(m,copies).cpu(),path_error=path_error.cpu())

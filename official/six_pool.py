"""Collect the exact four 32-step segments with fixed model weights and the normal adaptive restarts."""
import torch
from balance_feature import Pool
from dense_meter import N,DIM,begin
from six_archive import Prefix,COIN,snapshot,install,finish
from six_select import TABLE,RATIO

BURN=352
STEPS=BURN+128


def law(target):
    from grow_source import check_law
    from target_training import fingerprint
    d=target.draw
    check_law('growplain',d.p,d.q,d.ratio)
    assert fingerprint([d.p,d.q])==TABLE and fingerprint([d.ratio])==RATIO
    return d.p,d.q,d.cdf,d.ratio,TABLE


@torch.no_grad()
def collect(runner,target,policy,index,rank,ticks,arch=None):
    from clock_state import Recovery
    from pool_catalog import SIZE
    from target_training import fingerprint
    from risk_draw import RiskDraw
    warm=arch is None
    assert (ticks in (1024,16384)) if warm else (ticks==STEPS)
    env,alg=runner.env,runner.alg
    st=alg.storage
    raw=env.unwrapped
    a,d=target.acc,target.draw
    term=raw.termination_manager.get_term
    obs,rec=begin(env,target,policy,index,rank)
    base=0 if warm else arch['ticks']
    helper=Recovery(target,True)
    helper.bank=Prefix(N,SIZE,raw.device,rec['seed'],base)
    rec.update(coin=COIN+rec['seed'],prefix=base,loaded=None if warm else arch['digest'])
    counts=torch.zeros(5,dtype=torch.long,device=env.device)
    segment=torch.zeros((2,4),dtype=torch.long,device=env.device)
    pool=Pool()
    for start in range(0,ticks,32):
        assert st.step==0
        need=not warm and start>=BURN
        if need:
            draws=RiskDraw(st,rec['seed']+3,loss=True)
        for t in range(start,start+32):
            helper.remember(t,obs)
            if t==0 and not warm:
                install(helper,arch)
            slots=a.sampled_slots.long().clone()
            age=helper.age()
            if need:
                cells=a.sampled_cells.clone()
                w=d.ratio[slots]
                resumed=helper.bank.offset>0
                torch._assert_async((a.episode_ratio==1).all(),'unexpected split weight')
            act=alg.act(obs)
            d.tick=t+1
            obs,reward,done,extra=env.step(act)
            stop=done.bool().flatten()
            unsafe=term('abnormal')|term('assembly_contact_force')|term('oob')
            ok=term('success')&~unsafe
            bad=stop&~ok
            helper.complete(t+1,slots,age,stop,unsafe,obs,bad)
            alg.process_env_step(obs,reward,done,extra)
            counts.add_(torch.stack([term('solver_fault').sum(),stop.sum(),(stop&ok).sum(),
                                     (stop&unsafe).sum(),(bad&~unsafe).sum()]))
            if need:
                outcomes=torch.stack([torch.ones_like(stop),stop&ok,stop&unsafe,bad&~unsafe],1)
                segment.add_(torch.stack([(outcomes&mask[:,None]).sum(0) for mask in (~resumed,resumed)]))
                draws.record(cells,w,bad)
        alg.compute_returns(obs)
        helper.verify_dones(st)
        if need:
            pool.keep(st,draws)
        st.clear()
        if warm and (start+32)%1024==0:
            print('SIX_BUILD',rank,start+32,helper.count,flush=True)
    assert not counts[0] and counts[1]==counts[2:].sum()
    requests=torch.cat(d.requests)
    uniforms=torch.cat(d.tape)[:d.total]
    assert d.tick==ticks and d.total==N+int(counts[1])==len(requests)
    assert torch.equal(requests[:,1].long(),torch.searchsorted(d.cdf,uniforms,right=True))
    assert torch.equal(d.counts,d.draws[0]) and not d.at and not d.order
    rec.update(count=counts.tolist(),starts=d.total,slots=int((d.counts>0).sum()),nsteps=ticks,
               first_rng=fingerprint([uniforms[:N]]),resets=fingerprint([requests]))
    rec.update(**finish(helper,ticks,requests,int(counts[1]),arch))
    if warm:
        arch=snapshot(helper,ticks)
        rec.update(frozen=arch['digest'],seen=int((helper.bank.src>=0).sum()))
        return arch,rec
    assert pool.count==4 and segment[:,0].sum()==128*N
    assert segment[:,2:].sum().item()==int(pool.bank['failed'].sum())
    rec.update(rows=int(pool.bank['weights'].numel()),failed=int(pool.bank['failed'].sum()),
               mass=pool.mass,mean=pool.avg,sd=pool.sd,segment=segment.tolist())
    return pool,rec

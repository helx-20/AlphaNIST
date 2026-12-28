"""Measure native gradients on one ordered pool and two partitions of these exact columns."""
from pathlib import Path
import json
import os
import time
import torch
import torch.distributed as dist

from dense_meter import N,DIM,tables,begin,sweep
from balance_pool import staged,partitions
from balance_feature import Pool,Feature

WARM=352
STEPS=WARM+128
METHODS=('time','shuffle','balance')


def schedule(name):
    assert name in ('pilot','formal')
    return range(973000,973002) if name=='pilot' else range(974000,974096)


@torch.no_grad()
def sample(runner,target,policy,index,rank):
    from risk_draw import RiskDraw
    from target_training import fingerprint
    env,alg=runner.env,runner.alg
    st=alg.storage
    raw=env.unwrapped
    d,a=target.draw,target.acc
    term=raw.termination_manager.get_term
    obs,rec=begin(env,target,policy,index,rank)
    outcomes=torch.zeros(5,dtype=torch.long,device=env.device)
    pool=Pool()
    for start in range(0,STEPS,32):
        assert st.step==0
        need=start>=WARM
        if need:
            draws=RiskDraw(st,rec['seed']+3,loss=True)
        for step in range(start,start+32):
            if need:
                cells=a.sampled_cells.clone()
                w=d.ratio[a.sampled_slots.long()]
            act=alg.act(obs)
            d.tick=step+1
            obs,reward,done,extra=env.step(act)
            alg.process_env_step(obs,reward,done,extra)
            stop=done.bool().flatten()
            unsafe=term('abnormal')|term('assembly_contact_force')|term('oob')
            ok=term('success')&~unsafe
            outcomes.add_(torch.stack([term('solver_fault').sum(),stop.sum(),
                                      (stop&ok).sum(),(stop&unsafe).sum(),(stop&~ok&~unsafe).sum()]))
            if need:
                draws.record(cells,w,stop&~ok)
        alg.compute_returns(obs)
        if need:
            pool.keep(st,draws)
        st.clear()
    assert pool.count==4 and not outcomes[0] and outcomes[1]==outcomes[2:].sum()
    requests=torch.cat(d.requests)
    uniforms=torch.cat(d.tape)[:d.total]
    assert d.tick==STEPS and d.total==N+int(outcomes[1])==len(requests)
    assert torch.equal(requests[:,1].long(),torch.searchsorted(d.cdf,uniforms,right=True))
    assert torch.equal(d.counts,d.draws[0])
    rec.update(count=outcomes.tolist(),starts=d.total,slots=int((d.counts>0).sum()),
               first_rng=fingerprint([uniforms[:N]]),resets=fingerprint([requests]),
               nsteps=STEPS,rows=int(pool.bank['weights'].numel()),failed=int(pool.bank['failed'].sum()),
               mass=pool.mass,mean=pool.avg,sd=pool.sd)
    return pool,rec


@torch.no_grad()
def evaluate(alg,pool,r,pilot):
    from risk_draw import RiskDraw
    from target_training import fingerprint
    import numpy as np
    st=alg.storage
    dev=st.actions.device
    proj=Feature(alg.actor)
    sections={}
    common=None
    ready=[]
    raw=[]
    orders={'time':np.arange(4*N).reshape(4,N)}
    r['scores']={}
    for method in METHODS:
        fixed=[]
        vectors=[]
        logs=[]
        for j,ids in enumerate(orders[method]):
            draws=RiskDraw(st,r['seed']+3+j,loss=True)
            pool.replay(st,draws,ids)
            assert st.step==draws.cursor==32
            torch.cuda.manual_seed(r['seed']+5+j)
            g,z,err=proj.fixed(alg,draws,pool,method=='time')
            if method=='time':
                raw.append(z)
                ready.append(err)
            dist.all_reduce(g)
            fixed.append(g.mul_(.5))
            rng=torch.cuda.get_rng_state()
            pair,diag=sweep(alg,draws,pilot)
            assert torch.equal(torch.cuda.get_rng_state(),rng)
            assert pair.shape==(2,DIM) and torch.isfinite(pair).all()
            logs.append(dict(**diag,order=fingerprint([torch.from_numpy(ids)]),rng=fingerprint([rng])))
            vectors.append(pair.to(dev))
            st.clear()
        if method=='time':
            feat,offset=staged(torch.cat(raw),pool.aux())
            order2,r['scores']=partitions(feat,offset,r['seed']+10)
            assert np.array_equal(order2['time'],orders['time'])
            orders=order2
            r['projection']=dict(dim=offset,columns=feat.shape[1],gap=ready)
            del raw,feat
        ref=torch.stack(fixed).double()
        fixed_avg=ref.mean(0)
        if common is None:
            common=fixed_avg
            scale=ref.square().sum(1).mean().sqrt()
            assert scale>0 and torch.isfinite(scale)
        gap=float((fixed_avg-common).norm()/scale)
        assert gap<.001,(method,gap)
        native=torch.stack(vectors).double()
        mean=native.mean(0)
        within=(native-mean).square().sum(-1).mean(0)
        assert torch.isfinite(native).all() and (within>0).all()
        assert abs(sum(x['mass'] for x in logs)/(pool.mass*4*N*32)-1)<1.e-10
        assert sum(x['failure'] for x in logs)==r['failed']
        r.setdefault('groups',{})[method]=dict(
            entries=logs,fixed_error=gap,fixed_norm=float(common.norm()),
            fixed_within=float((ref-fixed_avg).square().sum(1).mean()),
            fixed_mean_shift=float((mean[0]-fixed_avg).norm()),within=within.tolist(),
            mean_sq=mean.square().sum(-1).tolist())
        sections[method]=mean.float().cpu()
    for k in range(4):
        assert len({v['entries'][k]['rng'] for v in r['groups'].values()})==1
    assert st.step==0 and len(set(x['order'] for v in r['groups'].values() for x in v['entries']))==12
    return torch.stack([sections[m] for m in METHODS])


def measure(runner,trial):
    from weighted_ppo import validate
    from target_training import fingerprint
    from state_risk import digest
    from more_plan import START
    alg=runner.alg
    assert runner.current_learning_iteration==84001 and runner.env.clip_actions is None
    assert trial.name=='growplain' and (alg.gamma,alg.lam,alg.entropy_coef)==(.995,.9,.006)
    validate(alg)
    assert dist.get_world_size()==2 and alg.is_multi_gpu and alg.actor.training
    rank=dist.get_rank()
    raw=runner.env.unwrapped
    target=raw.event_manager.get_term_cfg('reset_strategies').func.target_training
    path=Path(os.environ['NIST_TARGET_DIR'])
    assert path==target.folder and rank+80==raw.cfg.seed
    law=tables(target)['plain']
    run=os.environ['METER_PART']
    stamp=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=stamp()
    print('GROUP_BEGIN',rank,run,START,initial,flush=True)
    for i in schedule(run):
        start=time.monotonic()
        pool,rec=sample(runner,target,law,i,rank)
        sampled=time.monotonic()
        x=evaluate(alg,pool,rec,run=='pilot')
        del pool
        assert stamp()==initial and x.shape==(3,2,DIM) and torch.isfinite(x).all()
        if not rank:
            file=path/f'vector-{i}.pt'
            with file.open('xb') as f:
                torch.save(x,f)
            rec.update(file=digest(file))
        with (path/f'report-{i}-{rank}.json').open('x') as f:
            json.dump(dict(actor=START,network=initial,part=run,measure=rec),f,
                      sort_keys=True,allow_nan=False)
        print('GROUP_SAMPLE',rank,i,rec['count'],round(sampled-start,2),
              round(time.monotonic()-sampled,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('GROUP_END',rank,run,START,initial,flush=True)

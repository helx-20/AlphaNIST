"""Matched archived PPO replays after whole-column data selection on fresh physical pools."""
from pathlib import Path
import os,json,time
import numpy as np
import torch
import torch.distributed as dist
from balance_meter import sample, METHODS, STEPS, tables, N, DIM
from balance_pool import partitions, staged
from balance_feature import Feature
from shuffle_replay import replay, params, steps, perm_seed


def schedule(name):
    assert name in ('pilot','formal')
    return range(975000,975002) if name=='pilot' else range(976000,976096)


def serial(index,j):
    assert 0<=j<4
    if index in schedule('pilot'):
        return 69992+4*(index-975000)+j
    assert index in schedule('formal')
    return 70000+4*(index-976000)+j


def moments(x):
    """x[method,group,permutation,coordinate]. Keep full-group averages for cross-pool products."""
    assert x.ndim==4 and x.shape[:3]==(3,4,2)
    x=x.double()
    assert torch.isfinite(x).all()
    s=x.mean(2)
    p=s.mean(1)
    d=(x[:,:,0]-x[:,:,1]).square().sum(-1).mean(1)/2
    h=(s-p[:,None,:]).square().sum(-1).mean(1)
    v=x.square().sum(-1).mean((1,2))
    assert torch.allclose(h+d/2+p.square().sum(-1),v,rtol=1e-10,atol=1e-17)
    return p,dict(order=d.tolist(),dispersion=h.tolist(),second=v.tolist())


@torch.no_grad()
def lists(alg,pool,r):
    from risk_draw import RiskDraw
    proj=Feature(alg.actor)
    st=alg.storage
    raw=[]
    ready=[]
    first=np.arange(4*N).reshape(4,N)
    for j,ids in enumerate(first):
        draws=RiskDraw(st,r['seed']+3+j,loss=True)
        pool.replay(st,draws,ids)
        torch.cuda.manual_seed(r['seed']+5+j)
        g,z,err=proj.fixed(alg,draws,pool,True)
        assert torch.isfinite(g).all() and err<.001
        raw.append(z)
        ready.append(err)
        st.clear()
    feat,offset=staged(torch.cat(raw),pool.aux())
    split,r['scores']=partitions(feat,offset,r['seed']+10)
    assert np.array_equal(first,split['time'])
    r['projection']=dict(dim=offset,columns=feat.shape[1],gap=ready)
    return split


@torch.no_grad()
def evaluate(alg,pool,r,pilot):
    from risk_draw import RiskDraw
    from target_training import fingerprint
    st=alg.storage
    orders=lists(alg,pool,r)
    assert steps(alg)==1680020
    origin=params(alg.actor)
    initial=fingerprint([origin])
    lr=float(alg.learning_rate)
    assert lr==alg.optimizer.param_groups[0]['lr']
    x=torch.empty((3,4,2,DIM),device='cpu')
    r['groups']={}
    r.update(parameter=initial,lr=lr)
    for i,method in enumerate(METHODS):
        lines=[]
        for j,ids in enumerate(orders[method]):
            draws=RiskDraw(st,r['seed']+3+j,loss=True)
            pool.replay(st,draws,ids)
            assert st.step==draws.cursor==32
            rng=torch.cuda.get_rng_state()
            vectors,audit=replay(alg,draws.weights,serial(r['index'],j),r['rank'],pilot)
            assert torch.equal(rng,torch.cuda.get_rng_state())
            assert torch.equal(origin,params(alg.actor))
            assert steps(alg)==1680020 and st.step==32 and lr==alg.learning_rate
            for h,y in enumerate(vectors):
                x[i,j,h].copy_(y)
            lines.append(dict(ids=fingerprint([torch.from_numpy(ids)]),failure=int(draws.failed.sum()),
                              mass=float(draws.weights.double().sum()),**audit,
                              updates=[fingerprint([y]) for y in vectors]))
            st.clear()
        assert abs(sum(v['mass'] for v in lines)/(pool.mass*4*N*32)-1)<1.e-10
        assert sum(v['failure'] for v in lines)==r['failed']
        r['groups'][method]=lines
    for j in range(4):
        for h in (0,1):
            assert len({lines[j]['records'][h]['order'] for lines in r['groups'].values()})==1
    assert st.step==0 and len({v['ids'] for lines in r['groups'].values() for v in lines})==12
    p,detail=moments(x)
    r['moments']=detail
    return p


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
    print('UPDATE_BEGIN',rank,run,START,initial,flush=True)
    for i in schedule(run):
        start=time.monotonic()
        pool,rec=sample(runner,target,law,i,rank)
        sampled=time.monotonic()
        x=evaluate(alg,pool,rec,run=='pilot')
        del pool
        assert stamp()==initial and x.shape==(3,DIM) and x.dtype==torch.float64 and torch.isfinite(x).all()
        if not rank:
            file=path/f'vector-{i}.pt'
            with file.open('xb') as f:
                torch.save(x,f)
            rec.update(file=digest(file))
        with (path/f'report-{i}-{rank}.json').open('x') as f:
            json.dump(dict(actor=START,network=initial,part=run,measure=rec),f,
                      sort_keys=True,allow_nan=False)
        print('UPDATE_SAMPLE',rank,i,rec['count'],round(sampled-start,2),
              round(time.monotonic()-sampled,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('UPDATE_END',rank,run,START,initial,flush=True)

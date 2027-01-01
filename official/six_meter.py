"""Replay six draws from the same on-policy 4x candidate set. No training state escapes."""
from pathlib import Path
from types import SimpleNamespace
import os,json
import numpy as np
import torch
import torch.distributed as dist
from six_pool import collect,law,N,DIM,STEPS
from dense_meter import sweep
from energy_feature import Power,noise
from shuffle_replay import params,replay,steps
from six_select import ACTOR,NETS,ARMS,schedule,serial,sequence,choose,probabilities

LABELS=('sweep','first','update')


@torch.no_grad()
def evaluate(alg,draws,rec,pilot):
    from target_training import fingerprint
    seed=rec['seed']
    assert steps(alg)==2240020
    before=params(alg.actor)
    rec.update(parameter=fingerprint([before]),lr=float(alg.learning_rate))
    assert rec['lr']==alg.optimizer.param_groups[0]['lr']
    g,power,_,_=Power(alg.actor).read(alg,draws,SimpleNamespace(n=N,t=32),False)
    row=noise(g,power,32)
    dist.all_reduce(g)
    g.mul_(.5)
    torch.cuda.manual_seed(seed+5)
    means,diag=sweep(alg,draws,pilot)
    err=float((means[0].double()-g.cpu().double()).norm()/g.double().norm())
    assert err<.01 and draws.cursor==0,err
    rng=torch.cuda.get_rng_state()
    delta,meta=replay(alg,draws.weights,serial(rec['index']),rec['rank'],pilot)
    assert torch.equal(rng,torch.cuda.get_rng_state()) and torch.equal(params(alg.actor),before)
    assert alg.storage.step==32 and steps(alg)==2240020 and alg.learning_rate==rec['lr']
    # Preserve double precision for the cross-batch products of the averaged increments.
    x=torch.stack(delta).double()
    W=float((x[1]-x[0]).square().sum()/2)
    second=float(x.square().sum(1).mean())
    assert 0<W<=2*second and abs(float(x.mean(0).square().sum())+.5*W-second)<1e-10*second
    rec.update(power=row,gradient=diag,direct=err,permutations=meta,order_noise=W,
               update_square=second,updates=[fingerprint([v]) for v in delta])
    return torch.cat((g.cpu()[None].double(),means[1:2].double(),x.mean(0).cpu()[None]),dim=0)


@torch.no_grad()
def compare(alg,pool,parent,pilot):
    from risk_draw import RiskDraw
    from target_training import fingerprint
    i,r=parent['index'],parent['rank']
    w=pool.bank['weights']
    aux=pool.aux().numpy()[:,:3]
    maximum=w.amax(1).double().numpy()
    probs,meta=probabilities(aux,maximum)
    ids,selector,u=choose(i,r,probs)
    chosen={}
    vectors={}
    st=alg.storage
    keys=('index','rank','seed','table','material','count','initial','first_rng','resets','starts','slots')
    for m in sequence(i):
        assert st.step==0
        row={k:parent[k] for k in keys}
        draw=RiskDraw(st,parent['seed']+8,loss=True)
        sel=ids[m]
        pool.replay(st,draw,sel)
        q=probs[m]
        raw=w[sel].T.double()
        assert torch.equal(raw,draw.weights.cpu().double())
        adjusted=raw*torch.from_numpy(.25/q[sel])
        assert torch.isfinite(adjusted).all() and 0<adjusted.min()<=adjusted.max()<2.8
        draw.weights.copy_(adjusted.to(draw.weights))
        if m=='R':
            assert torch.equal(raw,adjusted)
        row.update(mode=m,ids=fingerprint([torch.from_numpy(sel)]),ticks=STEPS,
                   corrected=fingerprint([draw.weights]),max_weight=float(draw.weights.max()),
                   qmin=float(q.min()),qmax=float(q.max()),expected_fail=float(q@pool.bank['failed'].sum(1).double().numpy()),
                   initial_mass=float(raw.sum()),before=float(raw[draw.failed.cpu().bool()].sum()),
                   after=float(draw.weights[draw.failed.bool()].double().sum()))
        vectors[m]=evaluate(alg,draw,row,pilot)
        assert row['gradient']['failure']==int(draw.failed.sum())
        assert abs(row['gradient']['mass']-float(adjusted.sum()))<.02
        chosen[m]=row
        st.clear()
    for k in ('parameter','lr'):
        assert len({x[k] for x in chosen.values()})==1
    assert len({tuple(y['order'] for y in z['permutations']['records']) for z in chosen.values()})==1
    from six_noise import record
    assert alg.entropy_coef==.006
    sigma=alg.actor.distribution.std_param.detach().cpu()
    parent.update(**meta,offset=u,selector=selector,sequence=sequence(i),
                  noise=record(pool.bank,ids,probs,chosen,sigma))
    return chosen,torch.stack([vectors[m] for m in ARMS],1),torch.from_numpy(np.column_stack([aux,maximum,
              pool.bank['failed'].sum(1).double().numpy(),*[probs[m] for m in ARMS[1:]],
              (w.double()*pool.bank['failed']).sum(1).numpy()]))


def measure(runner,trial):
    from weighted_ppo import validate
    from target_training import fingerprint
    from state_risk import digest
    from more_plan import START
    alg=runner.alg
    assert runner.current_learning_iteration==112001 and runner.env.clip_actions is None
    assert trial.name=='growplain' and (alg.gamma,alg.lam,alg.entropy_coef)==(.995,.9,.006)
    validate(alg)
    assert dist.get_world_size()==2 and alg.is_multi_gpu and alg.actor.training
    rank=dist.get_rank()
    raw=runner.env.unwrapped
    target=raw.event_manager.get_term_cfg('reset_strategies').func.target_training
    path=Path(os.environ['NIST_TARGET_DIR'])
    assert path==target.folder and rank+94==raw.cfg.seed
    policy=law(target)
    g=int(os.environ['METER_GPU'])
    run=os.environ['METER_PART']
    stamp=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=stamp()
    print('SIX_BEGIN',rank,run,START,initial,flush=True)
    assert initial==NETS and START==ACTOR
    donor,ticks,indices=schedule(run,g)
    arch,warm=collect(runner,target,policy,donor,rank,ticks)
    assert stamp()==initial
    with (path/f'warm-{rank}.json').open('x') as f:
        json.dump(warm,f,sort_keys=True,allow_nan=False)
    print('SIX_WARM',rank,warm['valid'],warm['frozen'],flush=True)
    for i in indices:
        pool,rec=collect(runner,target,policy,i,rank,STEPS,arch)
        rows,x,inputs=compare(alg,pool,rec,run=='pilot')
        del pool
        assert stamp()==initial and x.shape==(3,len(ARMS),DIM) and torch.isfinite(x).all()
        dst=path/f'features-{i}-{rank}.pt'
        with dst.open('xb') as f:
            torch.save(inputs,f)
        rec.update(features=digest(dst))
        file=None
        if not rank:
            dst=path/f'vector-{i}.pt'
            with dst.open('xb') as f:
                torch.save(x,f)
            file=digest(dst)
        with (path/f'report-{i}-{rank}.json').open('x') as f:
            json.dump(dict(actor=START,network=initial,part=run,pool=rec,
                           rows=rows,file=file),f,sort_keys=True,allow_nan=False)
        print('SIX_SAMPLE',rank,i,*(rows[m]['gradient']['failure'] for m in ARMS),
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('SIX_END',rank,run,START,initial,flush=True)

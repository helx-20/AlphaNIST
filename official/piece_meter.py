"""Replay four draws from the same on-policy 4x candidate set. No training state escapes."""
from pathlib import Path
from types import SimpleNamespace
import os,json
import numpy as np
import torch
import torch.distributed as dist
from balance_meter import sample,tables,N,DIM,STEPS,sweep
from energy_feature import Power,noise
from shuffle_replay import params,replay,steps
from piece_select import ARMS,schedule,serial,sequence,layout,unpack

LABELS=('sweep','first','update')


@torch.no_grad()
def evaluate(alg,draws,rec,pilot):
    from target_training import fingerprint
    seed=rec['seed']
    assert steps(alg)==1680020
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
    assert alg.storage.step==32 and steps(alg)==1680020 and alg.learning_rate==rec['lr']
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
    a=(pool.bank['returns']-pool.bank['values']).squeeze(-1)
    f=pool.bank['failed'].to(w)
    assert w.dtype==a.dtype==torch.float32 and w.shape==a.shape==f.shape==(4*N,32)
    data=torch.stack((w,a,f),2).contiguous()
    pick,u=layout(data.numpy(),i,r)
    chosen={}
    vectors={}
    st=alg.storage
    keys=('index','rank','seed','table','material','count','initial','first_rng','resets','starts','slots')
    for m in sequence(i):
        assert st.step==0
        row={k:parent[k] for k in keys}
        draw=RiskDraw(st,parent['seed']+8,loss=True)
        ix,weights,diags=pick[m]
        raw=unpack(st,draw,pool,ix,weights)
        idx=torch.from_numpy(ix)
        fail=draw.failed.bool().cpu()
        assert torch.equal(w.flatten()[idx],raw.T.reshape(-1))
        assert torch.equal(a.flatten()[idx],(st.returns-st.values).squeeze(-1).T.flatten().cpu())
        assert torch.equal(f.flatten()[idx],fail.T.reshape(-1))
        adjusted=draw.weights.double().cpu()
        if m=='R':
            assert torch.equal(raw,adjusted)
        row.update(mode=m,ids=fingerprint([idx]),ticks=STEPS,**diags,
                   corrected=fingerprint([draw.weights]),max_weight=float(draw.weights.max()),
                   initial_mass=float(raw.sum()),before=float(raw[fail].sum()),after=float(adjusted[fail].sum()))
        vectors[m]=evaluate(alg,draw,row,pilot)
        assert row['gradient']['failure']==int(draw.failed.sum())
        assert abs(row['gradient']['mass']-float(adjusted.sum()))<.02
        chosen[m]=row
        st.clear()
    for k in ('parameter','lr'):
        assert len({x[k] for x in chosen.values()})==1
    assert len({tuple(y['order'] for y in z['permutations']['records']) for z in chosen.values()})==1
    parent.update(offset=u,sequence=sequence(i),predicted={m:pick[m][2]['predicted'] for m in ARMS})
    return chosen,torch.stack([vectors[m] for m in ARMS],1),data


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
    print('PIECE_BEGIN',rank,run,START,initial,flush=True)
    for i in schedule(run):
        pool,rec=sample(runner,target,law,i,rank)
        rows,x,inputs=compare(alg,pool,rec,run=='pilot')
        del pool
        assert stamp()==initial and x.shape==(3,4,DIM) and torch.isfinite(x).all()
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
        print('PIECE_SAMPLE',rank,i,*(rows[m]['gradient']['failure'] for m in ARMS),
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('PIECE_END',rank,run,START,initial,flush=True)

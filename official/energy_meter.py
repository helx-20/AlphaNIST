"""Conditional and observed minibatch variance after selection. No optimizer steps."""
from pathlib import Path
import json
import os
import time
import numpy as np
import torch
import torch.distributed as dist
from balance_meter import N,DIM,STEPS,WARM,tables,sample,sweep
from balance_pool import staged,partitions
from energy_feature import Power,noise
from energy_select import choose


METHODS=('time','balance','energy')


def schedule(name):
    assert name in ('pilot','formal')
    return range(977000,977002) if name=='pilot' else range(978000,978096)


def profile(pool,power,order):
    freq=np.bincount(order.ravel(),minlength=4*pool.n)
    assert np.all(freq<=4)
    keys=[]
    for k in range(5):
        ix=torch.from_numpy(freq==k)
        f=pool.bank['failed'][ix].double()
        w=pool.bank['weights'][ix].double()
        t=pool.bank['tasks'][ix]
        num=[int(f[t==j].sum()) for j in range(5)]
        mass=[float((f*w)[t==j].sum()) for j in range(5)]
        keys.append(dict(count=int(ix.sum()),failed=num,mass=mass,energy=float(power[ix.numpy()].sum())))
    assert sum(s['count'] for s in keys)==4*pool.n
    return keys


@torch.no_grad()
def evaluate(alg,pool,r,pilot):
    from risk_draw import RiskDraw
    from target_training import fingerprint
    st=alg.storage
    dev=st.actions.device
    proj=Power(alg.actor)
    sections=[]
    ready,raw,powers=[],[],[]
    orders={'time':np.arange(4*N).reshape(4,N)}
    for method in METHODS:
        vectors=[]
        logs=[]
        for j,ids in enumerate(orders[method]):
            draws=RiskDraw(st,r['seed']+3+j,loss=True)
            pool.replay(st,draws,ids)
            assert st.step==draws.cursor==32
            torch.cuda.manual_seed(r['seed']+5+2*j)
            rng=torch.cuda.get_rng_state()
            if method=='time':
                # A separate seed for the randomized basis, not the state used for minibatch order.
                with torch.random.fork_rng(devices=[dev.index] if dev.type=='cuda' else []):
                    torch.cuda.manual_seed(1000000000+r['seed']+2*j)
                    _,e,z,err=proj.read(alg,draws,pool,True)
                raw.append(z)
                powers.append(e)
                ready.append(err)
            g,actual,_,_=proj.read(alg,draws,pool,False)
            detail=noise(g,actual,pool.t)
            assert detail['shuffle']>0
            dist.all_reduce(g)
            g.mul_(.5)
            pair,diag=sweep(alg,draws,pilot)
            assert torch.equal(torch.cuda.get_rng_state(),rng)
            assert pair.shape==(2,DIM) and torch.isfinite(pair).all()
            diff=float((pair[0].double()-g.cpu().double()).norm()/g.double().norm().cpu())
            assert diff<.01,diff
            logs.append(dict(**diag,**detail,relative_sweep=diff,order=fingerprint([torch.from_numpy(ids)]),
                             true_norm=float(g.double().norm()),rng=fingerprint([rng])))
            vectors.append(torch.stack((g,pair[1].to(dev))))
            st.clear()
        if method=='time':
            aux=pool.aux()
            z=torch.cat(raw)
            feat,offset=staged(z,aux)
            splits,score=partitions(feat,offset,r['seed']+10)
            assert np.array_equal(splits['time'],orders['time'])
            orders['balance']=splits['balance']
            power=torch.cat(powers).numpy()
            count=pool.bank['failed'].sum(1).numpy()
            orders['energy'],r['selection']=choose(z.numpy(),power,pool.t,aux.numpy(),count,
                                                   orders['balance'],r['seed']+31)
            r['coverage']=profile(pool,power,orders['energy'])
            r['audit']=dict(orders={m:ids.tolist() for m,ids in orders.items()},failures=count.tolist(),
                            weight=pool.bank['weights'].double().sum(1).tolist(),aux=aux.tolist(),
                            failed_weight=(pool.bank['weights'].double()*pool.bank['failed']).sum(1).tolist(),
                            energy=power.tolist())
            r['scores']=score
            r['projection']=dict(dim=offset,columns=feat.shape[1],gap=ready)
            del raw,feat,z,powers
        native=torch.stack(vectors).double()
        mean=native.mean(0)
        within=(native-mean).square().sum(-1).mean(0)
        assert torch.isfinite(native).all() and (within>0).all()
        if method!='energy':
            assert abs(sum(x['mass'] for x in logs)/(pool.mass*4*N*32)-1)<1.e-10
        else:
            assert [x['failure'] for x in logs]==[x['failure'] for x in r['groups']['balance']['entries']]
        assert sum(x['failure'] for x in logs)==r['failed']
        r.setdefault('groups',{})[method]=dict(entries=logs,within=within.tolist(),
                                               mean_sq=mean.square().sum(-1).tolist())
        sections.append(mean.float().cpu())
    for k in range(4):
        assert len({v['entries'][k]['rng'] for v in r['groups'].values()})==1
    assert st.step==0
    return torch.stack(sections)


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
    print('ENERGY_BEGIN',rank,run,START,initial,flush=True)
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
        print('ENERGY_SAMPLE',rank,i,rec['count'],round(sampled-start,2),
              round(time.monotonic()-sampled,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('ENERGY_END',rank,run,START,initial,flush=True)

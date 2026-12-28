"""Conditional on a fixed, earlier set of recovery states, compare M and MR in paired batches."""
from pathlib import Path
from types import SimpleNamespace
import json,os
import torch
import torch.distributed as dist

from dense_meter import N,DIM,STEPS,tables,begin,sweep
from energy_feature import Power,noise
from return_index import Index,COIN
from shuffle_replay import params,replay,steps

ARMS=('M','MR')
LABELS=('sweep','first','update')


def schedule(run):
    assert run in ('pilot','formal')
    if run=='pilot':
        return 981979,512,range(981990,981992)
    return 981980,16384,range(982000,982064)


def serial(index):
    assert any(index in schedule(r)[2] for r in ('pilot','formal'))
    return 74000+index-982000


class Prefix(Index):
    """The warm-up ended before the measured sample began. Do not restore its coin stream."""
    def __init__(self,n,slots,device,seed,prefix):
        super().__init__(n,slots,device,seed)
        self.prefix=prefix
        self.available=torch.zeros((),device=device,dtype=torch.long)

    def pick(self,slot):
        self.available.add_((self.clock[slot]>0).sum())
        return super().pick(slot)

    def put(self,tick,slot,age,unsafe):
        return super().put(tick+self.prefix,slot,age,unsafe)


def snapshot(rec,ticks):
    from target_training import fingerprint
    b=rec.bank
    assert rec.calls==ticks and b.prefix==0
    ids=torch.where(b.clock>0)[0]
    state=rec.cache[ids]
    assert len(ids)>0 and (b.src[ids]>=0).all() and b.src.max()<ticks*b.n
    assert torch.isfinite(state).all() and (state[:,72]==ids).all()
    assert (state[:,73]==b.clock[ids]).all() and b.clock.max()<=342
    items=(b.src.clone(),b.clock.clone(),ids,state)
    return dict(ticks=ticks,items=items,digest=fingerprint(items))


def install(rec,arch):
    from target_training import fingerprint
    b=rec.bank
    src,clock,ids,state=arch['items']
    assert arch['ticks']==b.prefix and rec.calls==0 and not b.log and not len(b.next)
    assert not b.offset.any() and not (b.clock>0).any() and (b.src==-1).all()
    b.src.copy_(src)
    b.clock.copy_(clock)
    rec.cache[ids]=state
    assert fingerprint([b.src,b.clock,ids,rec.cache[ids]])==arch['digest']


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
def capture(runner,target,law,index,rank,pilot,mode,ticks,arch=None):
    from return_state import Recovery
    from pool_catalog import SIZE
    from target_training import fingerprint
    from risk_draw import RiskDraw
    assert mode in (*ARMS,'warm')
    warm=mode=='warm'
    assert (arch is not None)==(mode=='MR') and (warm or ticks==STEPS)
    env,alg=runner.env,runner.alg
    st=alg.storage
    raw=env.unwrapped
    a,d=target.acc,target.draw
    term=raw.termination_manager.get_term
    obs,rec=begin(env,target,law,index,rank)
    rec.update(mode=mode,ticks=ticks,initial_slots=fingerprint([a.sampled_slots]))
    base=arch['ticks'] if arch is not None else 0
    helper=None
    if mode!='M':
        helper=Recovery(target)
        helper.bank=Prefix(N,SIZE,raw.device,rec['seed'],base)
        rec.update(coin=COIN+rec['seed'],prefix=base,loaded=arch['digest'] if base else None)
    counts=torch.zeros(5,dtype=torch.long,device=env.device)
    segment=torch.zeros((2,4),dtype=torch.long,device=env.device)
    vector=None
    for start in range(0,ticks,32):
        assert st.step==0
        need=not warm and start==352
        if need:
            draws=RiskDraw(st,rec['seed']+8,loss=True)
        for t in range(start,start+32):
            if helper is not None:
                helper.remember(t,obs)
                if t==0 and arch is not None:
                    install(helper,arch)
                slots=a.sampled_slots.long().clone()
                age=helper.age()
            if need:
                cells=a.sampled_cells.clone()
                w=d.ratio[a.sampled_slots.long()]
                resumed=(helper.bank.offset>0 if helper is not None else torch.zeros_like(cells,dtype=torch.bool))
            act=alg.act(obs)
            if t==0:
                rec['action']=fingerprint([act])
            d.tick=t+1
            obs,reward,done,extra=env.step(act)
            stop=done.bool().flatten()
            unsafe=term('abnormal')|term('assembly_contact_force')|term('oob')
            ok=term('success')&~unsafe
            if helper is not None:
                helper.complete(t+1,slots,age,stop,unsafe,obs)
            alg.process_env_step(obs,reward,done,extra)
            counts.add_(torch.stack([term('solver_fault').sum(),stop.sum(),(stop&ok).sum(),
                                     (stop&unsafe).sum(),(stop&~ok&~unsafe).sum()]))
            if need:
                outcomes=torch.stack([torch.ones_like(stop),stop&ok,stop&unsafe,stop&~ok&~unsafe],1)
                segment.add_(torch.stack([(outcomes&mask[:,None]).sum(0) for mask in (~resumed,resumed)]))
                draws.record(cells,w,stop&~ok)
        alg.compute_returns(obs)
        if helper is not None:
            helper.verify_dones(st)
        if need:
            vector=evaluate(alg,draws,rec,pilot)
            assert segment[:,0].sum()==32*N and segment[:,2:].sum()==rec['gradient']['failure']
            rec['segment']=segment.tolist()
        st.clear()
        if warm and (start+32)%1024==0:
            print('CACHE_BUILD',rank,start+32,helper.count,flush=True)
    assert not counts[0] and counts[1]==counts[2:].sum()
    requests=torch.cat(d.requests)
    uniforms=torch.cat(d.tape)[:d.total]
    assert d.tick==ticks and d.total==N+int(counts[1])==len(requests)
    assert torch.equal(requests[:,1].long(),torch.searchsorted(d.cdf,uniforms,right=True))
    assert torch.equal(d.counts,d.draws[0])
    rec.update(count=counts.tolist(),starts=d.total,slots=int((d.counts>0).sum()),
               first_rng=fingerprint([uniforms[:N]]),resets=fingerprint([requests]))
    if helper is not None:
        z=helper.end(ticks)
        helper.p.mu.copy_(helper.mu)
        helper.p.friction.copy_(helper.friction)
        log=z.pop('rows')
        z['max_error']=float(z['max_error'].max())
        ids=log[:,0].long()
        use=log[:,1]>0
        assert len(ids)==int(counts[1]) and ((ids>=0)==use).all()
        t=requests[N:,0].cpu().long()//N
        assert (ids[use]//N<base+t[use]-1).all()
        from_warm=int((use&(ids<base*N)).sum())
        rec.update(recovery=z,available=int(helper.bank.available),from_warm=from_warm,
                   from_batch=z['count']-from_warm,events=fingerprint([log]),
                   left=helper.leftover(),valid=int((helper.bank.clock>0).sum()))
        if warm:
            vector=snapshot(helper,ticks)
            rec.update(frozen=vector['digest'],seen=int((helper.bank.src>=0).sum()))
        else:
            assert fingerprint(arch['items'])==arch['digest']
    assert vector is not None
    return rec,vector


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
    law=tables(target)['mildbag']
    run=os.environ['METER_PART']
    pilot=run=='pilot'
    stamp=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=stamp()
    print('CACHE_BEGIN',rank,run,START,initial,flush=True)
    donor,ticks,indices=schedule(run)
    warm,arch=capture(runner,target,law,donor,rank,pilot,'warm',ticks)
    assert stamp()==initial
    with (path/f'warm-{rank}.json').open('x') as f:
        json.dump(warm,f,sort_keys=True,allow_nan=False)
    print('CACHE_WARM',rank,warm['valid'],warm['frozen'],flush=True)
    for i in indices:
        rows={}
        vectors={}
        for m in ARMS[::(-1 if i%2 else 1)]:
            row,x=capture(runner,target,law,i,rank,pilot,m,STEPS,arch if m=='MR' else None)
            assert stamp()==initial and x.shape==(len(LABELS),DIM)
            rows[m]=row
            vectors[m]=x
        for k in ('first_rng','initial','initial_slots','action','parameter','lr'):
            assert rows['M'][k]==rows['MR'][k],(k,rows['M'][k],rows['MR'][k])
        assert [z['order'] for z in rows['M']['permutations']['records']]==[
            z['order'] for z in rows['MR']['permutations']['records']]
        file=None
        if not rank:
            dst=path/f'vector-{i}.pt'
            with dst.open('xb') as f:
                torch.save(torch.stack([vectors[m] for m in ARMS],1),f)
            file=digest(dst)
        with (path/f'report-{i}-{rank}.json').open('x') as f:
            json.dump(dict(actor=START,network=initial,part=run,rows=rows,file=file),f,
                      sort_keys=True,allow_nan=False)
        print('CACHE_SAMPLE',rank,i,rows['MR']['from_warm'],rows['MR']['from_batch'],
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('CACHE_END',rank,run,START,initial,flush=True)

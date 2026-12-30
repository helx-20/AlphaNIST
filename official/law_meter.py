"""Apply three positive proposal distributions to the original 84k target, restoring after every replay."""
from pathlib import Path
from types import SimpleNamespace
from itertools import permutations
import hashlib,json,os,io
import numpy as np
import torch
import torch.distributed as dist
from dense_meter import N,DIM,STEPS,begin,sweep
from energy_feature import Power,noise
from shuffle_replay import params,replay,steps

ARMS=('P','X','S')
LABELS=('sweep','first','update')
TARGET='c46504736b4099bf929691c3fd2200341b2c68682b52280980d0911505b262f4'
TABLES={'P':'bdcda13a910266769eba1949924ddc193a27c7e810556fc1c8286315c2697889',
        'X':'e3965024c73b8454d884b31b42ef0463ec0a674d0fd824f17c4d8267d00eee73',
        'S':'dcccf65fe6dca849c406166d8a87463ff21d4b04906f3552b792e3fcc1019319'}
RATIO={'P':'35fbfdf5bcf5885f887cd85f3189f379a8eeafcb523b2bbd32703fb719830d15',
       'X':'418e7d3c954426fe4c9c24ab3a9b76c3966eb7af3fa0b12639e789a1a680610e',
       'S':'a6b0acd2ea3eb9eea7ac47ea5bafeb802ebec2a614986da3d6289c7d02269be2'}
ARCHIVE='d4c538284463da66f0e577b53c675b4fae8c9155f49dacdc1a17baf7401991a7'


def schedule(part):
    assert part in ('pilot','formal')
    return range(1150998,1151000) if part=='pilot' else range(1151000,1151096)


def serial(index):
    assert any(index in schedule(r) for r in ('pilot','formal'))
    return index-1151000+85700


def sequence(index):
    serial(index)
    return tuple(permutations(ARMS))[index%6]


def fingerprint(*vals):
    return hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in vals)).hexdigest()


def read(path,p):
    assert p.dtype==torch.double and p.shape==(262144,) and fingerprint(p)==TARGET
    body=path.read_bytes()
    assert hashlib.sha256(body).hexdigest()==ARCHIVE
    out={}
    with np.load(io.BytesIO(body),allow_pickle=False) as tables:
        for label,k in (('X','X'),('S','slot')):
            q=torch.from_numpy(tables[k])
            assert q.shape==p.shape and q.dtype==p.dtype and fingerprint(p,q)==TABLES[label]
            assert q.min()>=.5/len(q) and abs(q.sum()-1.)<1e-11
            w=(p.cpu()/q).float()
            assert fingerprint(w)==RATIO[label]
            torch.testing.assert_close(q*w,p.cpu(),rtol=6.1e-8,atol=0.)
            cdf=q.cumsum(0)
            assert abs(cdf[-1]-1.)<1e-10
            cdf[-1]=1.
            assert (cdf.diff()>0).all()
            out[label]=(p,q.to(p.device),cdf.to(p.device),w.to(p.device),TABLES[label])
    return out


def laws(target):
    from more_plan import RECEIPT
    d=target.draw
    assert fingerprint(d.p,d.q)==RECEIPT['table']==TABLES['P']
    assert fingerprint(d.ratio)==RECEIPT['ratio']==RATIO['P']
    assert d.p.dtype==d.q.dtype==torch.double and d.ratio.dtype==torch.float
    assert d.cdf[-1]==1. and (d.cdf.diff()>0).all()
    torch.testing.assert_close(d.ratio.double()*d.q,d.p,rtol=6.1e-8,atol=0.)
    other=read(Path(os.environ['PROPOSALS']),d.p)
    return {'P':(d.p,d.q,d.cdf,d.ratio,TABLES['P']),**other}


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
def capture(runner,target,law,index,rank,pilot,m):
    from risk_draw import RiskDraw
    env,alg=runner.env,runner.alg
    st=alg.storage
    raw=env.unwrapped
    a,d=target.acc,target.draw
    term=raw.termination_manager.get_term
    obs,rec=begin(env,target,law,index,rank)
    rec.update(mode=m,ticks=STEPS,initial_slots=fingerprint(a.sampled_slots),ratio=fingerprint(d.ratio))
    assert rec['table']==TABLES[m] and d.ratios.shape==(1,len(d.p))
    counts=torch.zeros(5,dtype=torch.long,device=env.device)
    segment=torch.zeros(4,dtype=torch.long,device=env.device)
    vector=None
    for start in range(0,STEPS,32):
        assert st.step==0
        need=start==352
        if need:
            draws=RiskDraw(st,rec['seed']+8,loss=True)
        for t in range(start,start+32):
            if need:
                cells=a.sampled_cells.clone()
                w=d.ratio[a.sampled_slots.long()]
            act=alg.act(obs)
            if t==0:
                rec['action']=fingerprint(act)
            d.tick=t+1
            obs,reward,done,extra=env.step(act)
            stop=done.bool().flatten()
            unsafe=term('abnormal')|term('assembly_contact_force')|term('oob')
            ok=term('success')&~unsafe
            alg.process_env_step(obs,reward,done,extra)
            counts.add_(torch.stack([term('solver_fault').sum(),stop.sum(),(stop&ok).sum(),
                                     (stop&unsafe).sum(),(stop&~ok&~unsafe).sum()]))
            if need:
                segment.add_(torch.stack([torch.ones_like(stop),stop&ok,stop&unsafe,stop&~ok&~unsafe],1).sum(0))
                draws.record(cells,w,stop&~ok)
        alg.compute_returns(obs)
        if need:
            vector=evaluate(alg,draws,rec,pilot)
            assert segment[0]==32*N and segment[2:].sum()==rec['gradient']['failure']
            rec['segment']=segment.tolist()
        st.clear()
    assert not counts[0] and counts[1]==counts[2:].sum()
    requests=torch.cat(d.requests)
    uniforms=torch.cat(d.tape)[:d.total]
    assert d.tick==STEPS and d.total==N+int(counts[1])==len(requests)
    assert torch.equal(requests[:,1].long(),torch.searchsorted(d.cdf,uniforms,right=True))
    assert torch.equal(d.counts,d.draws[0])
    rec.update(count=counts.tolist(),starts=d.total,slots=int((d.counts>0).sum()),
               first_rng=fingerprint(uniforms[:N]),resets=fingerprint(requests))
    assert vector is not None
    return rec,vector


def measure(runner,trial):
    from weighted_ppo import validate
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
    plans=laws(target)
    run=os.environ['METER_PART']
    assert tuple(plans)==ARMS
    stamp=lambda:fingerprint(*alg.actor.state_dict().values(),*alg.critic.state_dict().values())
    initial=stamp()
    print('LAW_BEGIN',rank,run,START,initial,flush=True)
    for i in schedule(run):
        rows={}
        vectors={}
        for m in sequence(i):
            row,x=capture(runner,target,plans[m],i,rank,run=='pilot',m)
            assert stamp()==initial and x.shape==(len(LABELS),DIM)
            rows[m]=row
            vectors[m]=x
        for k in ('first_rng','parameter','lr','material'):
            assert len({row[k] for row in rows.values()})==1
        for k in ('initial_slots','initial','action','resets','ratio'):
            assert len({row[k] for row in rows.values()})==3
        assert len({tuple(t['order'] for t in r['permutations']['records']) for r in rows.values()})==1
        file=None
        if not rank:
            dst=path/f'vector-{i}.pt'
            with dst.open('xb') as f:
                torch.save(torch.stack([vectors[m] for m in ARMS],1),f)
            file=digest(dst)
        with (path/f'report-{i}-{rank}.json').open('x') as f:
            json.dump(dict(actor=START,network=initial,part=run,target=TARGET,
                           rows=rows,file=file,sequence=sequence(i)),f,sort_keys=True,allow_nan=False)
        print('LAW_SAMPLE',rank,i,*(rows[m]['count'][3] for m in ARMS),
              round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    dist.barrier()
    print('LAW_END',rank,run,START,initial,flush=True)

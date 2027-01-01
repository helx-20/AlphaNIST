"""Two independent order draws per arm. Accumulate actual policy gradients and PPO deltas."""
import copy
import torch
import torch.distributed as dist
from clean_schedule import ARMS,from_rollout,generator
from weighted_ppo import update
from target_training import fingerprint

def params(actor):
    return torch.cat([p.detach().flatten() for p in actor.parameters() if p.requires_grad])


def equal(a,b):
    if isinstance(a,torch.Tensor):
        assert a.device==b.device and a.dtype==b.dtype and torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,x in a.items():
            equal(x,b[k])
    elif isinstance(a,(list,tuple)):
        assert type(b)==type(a) and len(a)==len(b)
        for x,y in zip(a,b):
            equal(x,y)
    else:
        assert a==b


def snapshot(alg):
    return (alg.actor.state_dict(),alg.critic.state_dict(),alg.optimizer.state_dict(),
            alg.learning_rate,alg.storage.step)


def restore(alg,start):
    alg.actor.load_state_dict(start[0],strict=True)
    alg.critic.load_state_dict(start[1],strict=True)
    alg.optimizer.load_state_dict(copy.deepcopy(start[2]))
    alg.optimizer.zero_grad(set_to_none=True)
    alg.learning_rate=start[3]
    alg.storage.step=start[4]
    equal(snapshot(alg),start)


def steps(alg):
    states=alg.optimizer.state
    assert states and all('step' in v for v in states.values())
    value={int(v['step']) for v in states.values()}
    assert len(value)==1
    return value.pop()


def storage_key(s):
    return fingerprint([*list(s.observations[k] for k in sorted(s.observations.keys())),
                        s.actions,s.actions_log_prob,s.advantages,s.returns,s.values,
                        *s.distribution_params])


def order_seed(serial,rank,repetition):
    assert 1<=serial<5000 and rank in (0,1) and repetition in (0,1)
    return 73100000+64*serial+16*rank+8*repetition


def step(alg,ids,w):
    """Capture after reducing on both ranks, before clipping. Never replace the optimizer."""
    st=alg.storage
    lr=[]
    raw=[]
    def record(opt,args,kwargs):
        assert len(opt.param_groups)==1 and opt.param_groups[0]['lr']==alg.learning_rate
        lr.append(float(alg.learning_rate))
    reduce=alg.reduce_parameters
    local='reduce_parameters' in vars(alg)
    previous=st.mini_batch_generator
    save='mini_batch_generator' in vars(st)
    def observe():
        r=reduce()
        if not raw:
            raw.append(torch.cat([p.grad.detach().flatten() for p in alg.actor.parameters()
                                  if p.requires_grad]))
        return r
    h=alg.optimizer.register_step_post_hook(record)
    begin=steps(alg)
    try:
        alg.reduce_parameters=observe
        st.mini_batch_generator=generator(st,ids,w)
        with torch.enable_grad():
            loss,stats=update(alg)
    finally:
        h.remove()
        if local:
            alg.reduce_parameters=reduce
        else:
            del alg.reduce_parameters
        if save:
            st.mini_batch_generator=previous
        else:
            del st.mini_batch_generator
    assert len(raw)==1 and torch.isfinite(raw[0]).all() and raw[0].norm()>0
    assert steps(alg)==begin+20 and len(lr)==20 and st.step==0
    assert all(9.99e-6<=v<=.010001 for v in lr)
    assert all(torch.isfinite(torch.as_tensor(x)).all() for x in (*loss.values(),*stats.values()))
    return raw[0],lr


@torch.no_grad()
def replay(alg,mass,serial,rank,pilot):
    st=alg.storage
    assert st.step==32 and steps(alg)==1680020
    assert mass.shape==(32,4096) and (mass>0).all() and mass.max()<=2.
    start=copy.deepcopy(snapshot(alg))
    initial=params(alg.actor)
    assert initial.shape==(1749136,)
    distn=alg.actor.distribution
    saved=distn._distribution
    device=mass.device
    assert device.type=='cuda' and device.index is not None
    seed_keys=[]
    before=storage_key(st)
    rng=[torch.get_rng_state(),torch.cuda.get_rng_state(device)]
    record=[]
    values=[]
    with torch.random.fork_rng(devices=[device.index]):
        try:
            for rep in ([0,1,0] if pilot else [0,1]):
                restore(alg,start)
                distn._distribution=saved
                seed=order_seed(serial,rank,rep)
                book,frozen=from_rollout(alg,mass,seed)
                seed_keys.append(fingerprint([book['same'][0]]))
                r=dict(repetition=rep,seed=seed,first=seed_keys[-1],approx=frozen.tolist(),methods={})
                xs=[]
                for method in ARMS:
                    restore(alg,start)
                    distn._distribution=saved
                    ids,w=book[method]
                    torch.cuda.manual_seed(seed+7)
                    grad,rates=step(alg,ids,w)
                    delta=params(alg.actor)-initial
                    assert grad.shape==delta.shape and delta.norm()>0 and torch.isfinite(delta).all()
                    x=torch.stack((grad,delta))
                    r['methods'][method]=dict(rates=rates,selection=fingerprint([ids,w]),
                        vector=fingerprint([x]),norm=fingerprint([*alg.actor.buffers(),*alg.critic.buffers()]))
                    xs.append(x.cpu())
                assert len({x['norm'] for x in r['methods'].values()})==1
                values.append(torch.stack(xs))
                record.append(r)
                del book
        finally:
            restore(alg,start)
            distn._distribution=saved
    equal(rng,[torch.get_rng_state(),torch.cuda.get_rng_state(device)])
    assert storage_key(st)==before and seed_keys[0]!=seed_keys[1]
    repeat_error=None
    if pilot:
        assert seed_keys[0]==seed_keys[2]
        for m in ARMS:
            for k in ('rates','selection','norm'):
                assert record[0]['methods'][m][k]==record[2]['methods'][m][k]
        ref=values[0].double()
        gap=(ref-values[2].double()).norm(dim=-1)/ref.norm(dim=-1)
        repeat_error=gap.tolist()
        assert gap.amax()<1.e-4,repeat_error
    y=torch.stack(values[:2])
    assert y.shape==(2,len(ARMS),2,1749136)
    diff=y[:,0,0].double()-y[:,1,0].double()
    assert (diff.norm(dim=-1)/y[:,0,0].double().norm(dim=-1)).amax()<1.e-5
    return y,dict(serial=serial,data=before,mass=fingerprint([mass]),repeat_error=repeat_error,samples=record)

"""Re-run the deployed weighted update from held rollouts with independent index orders."""
import copy
import torch
from risk_draw import RiskDraw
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


def perm_seed(index,rank,repeat):
    assert 0<=index<100000 and rank in (0,1) and repeat in (0,1)
    return 25760000+16*index+4*rank+repeat


def update_once(alg,mass,seed,device):
    st=alg.storage
    n=mass.numel()
    assert n%4==0 and st.step==32
    source=torch.Generator(device=device).manual_seed(seed)
    if device.type=='cuda':
        torch.cuda.set_rng_state(source.get_state(),device)
    else:
        torch.set_rng_state(source.get_state())
    order=torch.randperm(n,device=device,generator=source)
    draw=RiskDraw(st,seed+2,loss=True)
    draw.weights.copy_(mass)
    draw.tasks.zero_()
    draw.failed.zero_()
    draw.cursor=32
    expected=(mass.double().flatten()*(n/mass.double().sum())).float()
    acts=st.actions.flatten(0,1)
    old=st.actions_log_prob.flatten(0,1)
    count=[]
    def verify(num_mini_batches,num_epochs):
        assert (num_mini_batches,num_epochs)==(4,5)
        for t,b in enumerate(draw.batches(4,5)):
            part=t%4
            sel=order[part*n//4:(part+1)*n//4]
            torch._assert_async((b.actions==acts[sel]).all(),'action order')
            torch._assert_async((b.old_actions_log_prob==old[sel]).all(),'logp order')
            torch._assert_async((b.loss_weight==expected[sel]).all(),'rollout weights')
            count.append(t)
            yield b
    was='mini_batch_generator' in vars(st)
    previous=st.mini_batch_generator
    rates=[]
    def record(opt,args,kwargs):
        assert len(opt.param_groups)==1 and opt.param_groups[0]['lr']==alg.learning_rate
        rates.append(float(alg.learning_rate))
    handle=alg.optimizer.register_step_post_hook(record)
    st.mini_batch_generator=verify
    at=steps(alg)
    try:
        with torch.enable_grad():
            loss,stats=update(alg)
    finally:
        handle.remove()
        if was:
            st.mini_batch_generator=previous
        else:
            del st.mini_batch_generator
    assert count==list(range(20)) and draw.total==n*5 and draw.cursor==st.step==0
    assert len(rates)==20 and all(1.e-6<t<.011 for t in rates) and steps(alg)==at+20
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in [*loss.values(),*stats.values()])
    norm=fingerprint([*alg.actor.buffers(),*alg.critic.buffers()])
    return dict(seed=seed,order=fingerprint([order]),rates=rates,step=at,normalization=norm,
                actor=fingerprint(list(alg.actor.state_dict().values())),critic=fingerprint(list(alg.critic.state_dict().values())))


def replay(alg,mass,index,rank,trial):
    assert (mass>0).all() and mass.max()<2.8 and mass.shape==(32,alg.storage.num_envs)
    assert all(p.grad is None for p in list(alg.actor.parameters())+list(alg.critic.parameters()))
    device=mass.device
    seq=[0,1,0] if trial else [0,1]
    start=copy.deepcopy(snapshot(alg))
    initial=params(alg.actor)
    distribution=alg.actor.distribution
    old_dist=distribution._distribution
    meta=[]
    vectors=[]
    with torch.random.fork_rng(devices=[device.index] if device.type=='cuda' else []):
        try:
            for repeat in seq:
                restore(alg,start)
                data=update_once(alg,mass,perm_seed(index,rank,repeat),device)
                v=params(alg.actor)-initial
                assert torch.isfinite(v).all() and v.norm()>0.
                meta.append(data)
                vectors.append(v)
        finally:
            restore(alg,start)
            distribution._distribution=old_dist
    assert meta[0]['order']!=meta[1]['order']
    assert len({m['normalization'] for m in meta})==1
    check=None
    if trial:
        assert meta[0]['order']==meta[2]['order']
        err=vectors[0].double()-vectors[2].double()
        check=dict(rates=meta[0]['rates']==meta[2]['rates'],identical=meta[0]==meta[2],
                   peak=float(err.abs().max()),relative=float(err.norm()/vectors[0].double().norm()))
        assert check['rates'] and check['relative']<1.e-4,check
    return vectors[:2],dict(records=meta,repeat=check)

"""Read-only tracing of signed policy standard deviation updates on the actual minibatch path."""
import json,os
from pathlib import Path
import numpy as np
import torch

# Each term is a descent direction, not a derivative of loss.
PARTS=('entropy','initial','drift','clip_high','clip_low','offset_clip','active')


@torch.no_grad()
def terms(old,new,actions,adv,ratio,w,epsilon,entropy,shift):
    u,s=old
    m,d=new
    a=adv.flatten()
    assert a.shape==w.shape==ratio.shape==(len(actions),)
    assert actions.shape==u.shape==s.shape==m.shape==d.shape==(len(actions),8)
    high=ratio>1.+epsilon
    low=ratio<1.-epsilon
    pos=high&(a>0)
    neg=low&(a<0)
    def score(mu,sigma):
        return (((actions-mu)/sigma).square()-1.)/sigma
    def mean(scalar,v):
        return (scalar[:,None].double()*v.double()).mean(0)
    base=mean(a*w,score(u,s))
    z=score(m,d)
    full=mean(a*w*ratio,z)
    up=mean(-a*w*ratio*pos,z)
    down=mean(-a*w*ratio*neg,z)
    ent=mean(w*entropy,d.reciprocal())
    centered=a-shift
    out=(high&(centered>0))|(low&(centered<0))
    offset=up+down+mean(centered*w*ratio*out,z)
    active=mean(a*w*ratio*~(pos|neg),z)+ent
    return torch.stack((ent,base,full-base,up,down,offset,active))


def schedule(part):
    assert part in ('formal','pilot')
    return range(1186998,1187000) if part=='pilot' else range(1187000,1187024)


def serial(i):
    assert i in schedule('formal') or i in schedule('pilot')
    return 93700+i-1187000


def replay(alg,draw,rec,pool,trial):
    import shuffle_replay as sr
    old=sr.update.__globals__['terms']
    opt=alg.optimizer
    group,=opt.param_groups
    assert type(opt).__name__=='Adam' and not any(group.get(k) for k in ('weight_decay','amsgrad','maximize'))
    sigma=dict(alg.actor.named_parameters())['distribution.std_param']
    assert sigma.shape==(8,) and sigma.requires_grad
    index=serial(rec['index'])
    start=sr.params(alg.actor)
    assert torch.equal(start[622976:622984],sigma)
    st=alg.storage
    raw=st.returns-st.values
    shift=(pool.avg-raw.mean())/(raw.std()+1.e-8)
    cpu=torch.get_rng_state()
    gpu=torch.cuda.get_rng_state()
    subs=[]
    def track(alg,b,logp,values,entropy,w):
        r=old(alg,b,logp,values,entropy,w)
        with torch.no_grad():
            ratio=(logp.flatten()-b.old_actions_log_prob.flatten()).exp()
            parts=terms(b.old_distribution_params,alg.actor.output_distribution_params,b.actions,
                        b.advantages,ratio,w,alg.clip_param,alg.entropy_coef,shift)
            state=opt.state[sigma]
            subs.append(dict(parts=parts,s0=sigma.detach().clone(),m0=state['exp_avg'].clone(),
                             v0=state['exp_avg_sq'].clone(),rate=opt.param_groups[0]['lr']))
        return r
    def grad(g):
        assert subs and 'raw' not in subs[-1]
        subs[-1]['raw']=g.detach().clone()
    def after(o,args,kwargs):
        state=o.state[sigma]
        assert subs and 'post' not in subs[-1]
        subs[-1].update(post=sigma.grad.detach().clone(),s=sigma.detach().clone(),
                        m=state['exp_avg'].clone(),v=state['exp_avg_sq'].clone())
    handle=opt.register_step_post_hook(after)
    hook=sigma.register_hook(grad)
    sr.update.__globals__['terms']=track
    try:
        delta,meta=sr.replay(alg,draw.weights,index,rec['rank'],trial)
    finally:
        sr.update.__globals__['terms']=old
        handle.remove()
        hook.remove()
    assert torch.equal(torch.get_rng_state(),cpu) and torch.equal(torch.cuda.get_rng_state(),gpu)
    assert torch.equal(sr.params(alg.actor),start) and sr.steps(alg)==1680020 and st.step==32
    assert len(subs)==(60 if trial else 40)
    if trial:
        # Replay from the restored snapshot with no hooks as a separate flow parity check.
        ref,unseen=sr.replay(alg,draw.weights,index,rec['rank'],False)
        assert torch.equal(torch.get_rng_state(),cpu) and torch.equal(torch.cuda.get_rng_state(),gpu)
        for x,y in zip(delta,ref,strict=True):
            assert torch.isfinite(x-y).all() and (x-y).norm()<1.e-4*y.norm()
        assert all(a['order']==b['order'] and a['rates']==b['rates']
                   for a,b in zip(meta['records'][:2],unseen['records'],strict=True))
    out={k:torch.stack([x[k] for x in subs]).cpu().double().numpy()
         for k in ('parts','s0','m0','v0','raw','post','s','m','v')}
    assert all(np.isfinite(v).all() for v in out.values())
    assert np.max(abs(out['raw']+out['parts'][:,-1]))<3.e-6
    rates=[x['rate'] for x in subs]
    assert rates==sum((r['rates'] for r in meta['records']),[])
    assert np.array_equal(out['s'][[19,39]]-out['s0'][[0,20]],
                          torch.stack(delta)[:,622976:622984].cpu().double().numpy())
    return dict(shift=shift.item(),steps={k:v.tolist() for k,v in out.items()},rates=rates,
                order=[r['order'] for r in meta['records']],meta=meta['repeat'],eps=group['eps'],
                betas=list(group['betas']),parity=trial)


@torch.no_grad()
def measure(runner,trial):
    from weighted_ppo import validate
    from target_training import fingerprint
    from more_plan import START
    from balance_meter import sample,tables,N
    from shuffle_replay import steps
    from risk_draw import RiskDraw
    import torch.distributed as dist
    import piece_select as src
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
    assert initial=='5906283a449a8fc50caaf5ca09cc375e2c3592829543d05c9301b6f9e82c562a'
    print('TURN_BEGIN',rank,run,START,initial,flush=True)
    # Keep the pinned 32-row layout and use a nonoverlapping dictionary of selection seeds.
    src.serial=serial
    for i in schedule(run):
        pool,rec=sample(runner,target,law,i,rank)
        bank=pool.bank
        data=torch.stack((bank['weights'],bank['returns'].squeeze(-1)-bank['values'].squeeze(-1),
                          bank['failed'].float()),2).contiguous()
        pick,u=src.layout(data.numpy(),i,rank)
        arms={}
        st=alg.storage
        for code in ('RW' if i%2==0 else 'WR'):
            assert st.step==0
            draw=RiskDraw(st,rec['seed']+8,loss=True)
            ix,weights,diag=pick[code]
            original=src.unpack(st,draw,pool,ix,weights)
            if code=='R':
                assert torch.equal(original,draw.weights.double().cpu())
            assert torch.equal(data[:,:,1].flatten()[torch.from_numpy(ix)],
                               (st.returns-st.values).squeeze(-1).T.flatten().cpu())
            z=replay(alg,draw,rec,pool,run=='pilot')
            z.update(selection=fingerprint([torch.from_numpy(ix)]),failed=int(draw.failed.sum()))
            arms[code]=z
            st.clear()
        assert arms['R']['order']==arms['W']['order'] and arms['R']['selection']!=arms['W']['selection']
        assert stamp()==initial and steps(alg)==1680020
        del pool
        with (path/f'turn-{i}-{rank}.json').open('x') as f:
            json.dump(dict(actor=START,network=initial,part=run,pool=rec,offset=u,arms=arms),
                      f,sort_keys=True,allow_nan=False,separators=(',',':'))
        print('TURN_SAMPLE',rank,i,arms['R']['failed'],arms['W']['failed'],flush=True)
    dist.barrier()
    print('TURN_END',rank,run,START,initial,flush=True)

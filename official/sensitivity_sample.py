"""Dense one-rollout data for action-dependent clean-success prediction. No clones or updates."""
import json,os
from pathlib import Path
import torch
import torch.distributed as dist
from cycle_rollout import begin
from fork_head import load_frozen,representation
from mirror_noise import snapshot,replay
from refit_head import OLD
from target_training import fingerprint
from state_risk import digest

W=4096
MAX=350
NAMES=('large_gear','square16','square12','round8','RJ45')
FIELDS=('policy_150','mean_8','critic','safety','timeout','innovation_8')


def pack(segments,slot,task,origin,sd,last,result):
    """Time-major live rows -> contiguous first-episode rows, retaining all first terminals."""
    n=len(slot)
    assert len(task)==len(origin)==len(last)==len(result)==n
    block=torch.cat(segments,0)
    assert block.shape[1:]==(169,) and block.dtype==torch.float32
    assert last.min()>0 and last.max()<=MAX and ((result>=0)&(result<=2)).all()
    assert len(block)==int(last.sum())
    live=(torch.arange(MAX,device=last.device)[:,None]<last[None,:])
    t,j=torch.where(live)
    offset=last.cumsum(0)-last
    ix=offset[j]+t
    assert torch.equal(torch.bincount(ix,minlength=len(block)),torch.ones_like(ix))
    assert torch.isfinite(block).all() and (origin>0).all() and (origin<2.097).all()
    assert (block[:,159:161]>=0).all() and (block[:,159:161].sum(1)<=1.000001).all()
    assert (slot>=0).all() and (slot<262144).all() and (task>=0).all() and (task<5).all()
    assert sd.shape==(8,) and (sd>0).all() and sd.isfinite().all()
    out=torch.empty_like(block)
    out[ix]=block
    return dict(data=out.cpu(),steps=last.cpu().short(),label=result.cpu().char(),slot=slot.cpu().int(),
                task=task.cpu().char(),weight=origin.cpu(),sd=sd.cpu(),fields=FIELDS,tasks=NAMES)


@torch.no_grad()
def sample(runner,copier,model,i,rank):
    env,alg=runner.env,runner.alg
    raw=env.unwrapped
    get=raw.termination_manager.get_term
    acc=copier.acc
    draw=acc.target_training.draw
    obs,order,origin,task,entry=begin(env,copier,i,rank)
    assert len(order)==W and (alg.gamma,alg.lam,alg.entropy_coef)==(.995,.9,.006)
    assert not alg.rnd and not alg.actor.is_recurrent and not alg.critic.is_recurrent
    slot=acc.sampled_slots.clone().long()
    last=torch.zeros_like(slot)
    why=last-1
    err=last.new_zeros(())
    segments=[]
    rows=torch.empty(32,W,169,dtype=torch.float32,device=slot.device)
    valid=torch.empty(32,W,dtype=torch.bool,device=slot.device)
    assert alg.storage.step==0
    for t in range(352):
        live=why<0
        age=raw.episode_length_buf.long()
        torch._assert_async(((~live)|((age==t)&(slot==acc.sampled_slots))).all(),'first reset mismatch')
        before=snapshot(slot.device)
        act=alg.act(obs)
        after=snapshot(slot.device)
        mu,sd=alg.transition.distribution_params
        eps=replay(mu,sd,act,before,after)
        if t==0:
            scale=sd[0].clone()
        torch._assert_async((sd==scale).all(),'policy noise changed')
        value=alg.transition.values.flatten()
        policy=obs['policy']
        cloud=obs['perception'].reshape(W,768,3)[:,::16].flatten(1)
        prob=representation(model,torch.cat([policy,cloud],1),value,age)[:,256:258].float()
        rows[t%32]=torch.cat((policy,mu,value[:,None],prob,eps),1)
        valid[t%32]=live
        assert torch.equal(snapshot(slot.device),after)
        draw.tick=t+1
        obs,reward,ended,extras=env.step(act)
        err+=get('solver_fault').long().sum()
        closed=ended.flatten().bool()
        unsafe=get('abnormal')|get('assembly_contact_force')|get('oob')
        code=torch.where(unsafe,1,torch.where(get('success'),0,2))
        last+=live.long()
        why=torch.where(closed&live,code,why)
        alg.process_env_step(obs,reward,ended,extras)
        copier.restore(closed)
        if t%32==31:
            assert alg.storage.step==32
            alg.storage.clear()
            segments.append(rows[valid])
    assert int(err)==0,('SOLVER_FAULT',int(err))
    record=pack(segments,slot,task,origin,scale,last,why)
    entry.update(rows=int(last.sum()),totals=torch.bincount(why,minlength=3).tolist(),draws=draw.total,
                 solver=int(err),sd=scale.tolist(),n=W,record=fingerprint([record[k] for k in
                   ('steps','label','slot','task','weight','sd')]))
    return entry,record


def measure(runner,trial):
    from pool_clone import MixedClone
    from weighted_ppo import validate
    from more_plan import START,TABLE
    from grow_source import check_law
    assert trial.name=='growplain' and dist.get_world_size()==2 and trial.first==74
    rank=dist.get_rank()
    alg=runner.alg
    validate(alg)
    assert runner.current_learning_iteration==72001 and runner.env.clip_actions is None
    alg.train_mode()
    context=MixedClone(runner.env.unwrapped)
    target=context.acc.target_training
    check_law(trial.name,target.draw.p,target.draw.q,target.draw.ratio)
    risk=target.proposal['risk']
    path=Path(os.environ['NIST_TARGET_DIR'])
    start,count=int(os.environ['FROZEN_BEGIN']),int(os.environ['FROZEN_COUNT'])
    assert os.environ['FROZEN_ARM']=='judge' and start>=40000
    frozen=load_frozen(os.environ['FORK_FILE'],OLD,runner.env.device)
    get_state=lambda:fingerprint([*alg.actor.state_dict().values(),*alg.critic.state_dict().values()])
    initial=get_state()
    assert (frozen['actor'],frozen['law'],frozen['risk'],frozen['nets'])==(START,TABLE,risk,initial)
    print('FROZEN_START',rank,START,TABLE,risk,initial,count,start,flush=True)
    for i in range(start,start+count):
        entry,record=sample(runner,context,frozen['model'],i,rank)
        assert get_state()==initial
        entry.update(actor=START,table=TABLE,risk=risk,nets=initial,source=digest(Path(__file__)))
        dest=path/f'one-{i}-{rank}.pt'
        with dest.open('xb') as f:
            torch.save(record,f)
        entry['file']=digest(dest)
        with (path/f'one-{i}-{rank}.json').open('x') as f:
            json.dump(entry,f,sort_keys=True,allow_nan=False)
        print('FROZEN_BLOCK',rank,i,entry['rows'],entry['totals'],round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        del record
    dist.barrier()
    print('FROZEN_END',rank,count,initial,flush=True)

"""Unbranched, unfiltered trajectories from clean training starts. No optimizer and no evaluation outcomes."""
from pathlib import Path
import os,time
from initial_screen import EVAL,BANK,digest,data,program
FIVE='c6cd68f211fbc7c518857be8a13520000474f2d62bd66180fedc2294dcbe58c9'
from noise_law import apply
from stable_engine import configure,backend

START=os.environ.get('ACTOR_ID')
N=2560
REPEAT=4


def run(self,torch,TASKS,bank,output,seed):
    from guard import execute,limits
    e=self.env
    u=e.unwrapped
    assert u.num_envs==N and int(e.max_episode_length)==350
    engine=backend(u,'n')
    device=e.device
    a=self.alg.actor
    src=Path(os.environ['MODEL'])
    assert digest(src)==START
    model=torch.load(src,map_location=device,weights_only=False)
    now=int(os.environ['ITERATION'])
    assert now in (116000,118000,120000) and model['iter']==now
    assert [int(v['step']) for v in model['optimizer_state_dict']['state'].values()]==[20*(now+1)]*45
    a.load_state_dict(model['actor_state_dict'])
    expected=model['actor_state_dict']['distribution.std_param'].flatten()
    assert expected.shape==(8,) and torch.isfinite(expected).all() and expected.min()>0
    a.eval()
    apply(a.distribution)
    clip=limits(device,.9)
    b=data(bank.parents[2],0)
    acc=u.event_manager.get_term_cfg('reset_strategies').func
    variant=u.event_manager.get_term_cfg('assembly_variants').func
    assert b['info']==dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    assert list(TASKS)==b['info']['tasks']
    tags=torch.tensor([variant.variant_names.index(t) for t in TASKS],device=device)
    state=b['state'].to(device)
    cell=b['cells'].to(device)
    sig='8a39d2abd3999ab73c34db2476849cddf303ce389b35826850f9a700589b4a90'
    eligible=torch.arange(262144)
    rank=seed-int(os.environ['FIRST_RANK'])
    assert rank in range(4)
    # One full independent permutation per card, one trajectory per slot here.
    rng=torch.Generator().manual_seed(int(os.environ['SHUFFLE_START'])+rank)
    order=eligible[torch.randperm(len(eligible),generator=rng)].to(device)
    n=len(order)
    count=0
    reset=acc._sampler.reset
    lane=torch.arange(N,device=device)
    serial=torch.full_like(lane,-1)
    slots=serial.clone()
    def forced(*,env_ids):
        nonlocal count
        ticket=torch.arange(count,count+len(env_ids),device=device)
        count+=len(env_ids)
        idx=order[ticket%n]
        serial[env_ids]=ticket
        slots[env_ids]=idx
        acc.state_data[env_ids]=state[idx]
        acc.state_cell_indices[env_ids]=cell[idx]
        out=reset(env_ids=env_ids,state_ids=lane.to(acc.sampled_slots.dtype))
        actual=out.torch if hasattr(out,'torch') else out
        torch._assert_async((actual[env_ids]==env_ids).all(),'unexpected gather')
        return out
    acc._sampler.reset=forced
    e.reset()
    assert count==N and torch.equal(acc.sampled_slots,lane)
    assert torch.equal(u.scene['robot'].data.joint_pos.torch,state[slots,13:22])
    obs=e.get_observations()
    init=torch.zeros((N,294),device=device)
    copy=init.clone()
    spot=torch.zeros_like(slots)
    term=u.termination_manager
    gen=torch.Generator(device=device).manual_seed(seed+410000)
    torch.manual_seed(seed+50000)
    progress=0
    data_x=torch.empty((n,2,294),device=device)
    meta=torch.full((n,6),-1,device=device,dtype=torch.int32)
    start=time.monotonic()
    for t in range(50000):
        rows=slots.clone()
        tick=serial.clone()
        age=u.episode_length_buf.long().clone()
        torch._assert_async((variant.variant_ids==tags[cell[rows].long()%5]).all(),'task')
        torch._assert_async((acc.sampled_slots==lane).all(),'slots')
        torch._assert_async(((u.scene['robot'].data.joint_pos.torch==state[rows,13:22]).all(1)|(age!=0)).all(),'pose')
        x=torch.cat((obs['policy'],obs['perception'].reshape(N,768,3)[:,::16].flatten(1)),1)
        init.copy_(torch.where((age==0)[:,None],x,init))
        take=torch.rand(N,device=device,generator=gen)*(age+1)<1
        copy.copy_(torch.where(take[:,None],x,copy))
        spot.copy_(torch.where(take,age,spot))
        action=a(obs,stochastic_output=True)
        if t==0:
            q=a.distribution
            mu,sd=q._distribution.loc,q._distribution.scale
            base=q.std_param.detach().clamp(*q.std_range)
            assert torch.equal(sd,base.expand_as(sd)*.4) and torch.equal(sd[0],.4*expected.clamp(*q.std_range))
            print('NOISE',rank,sd[0].tolist(),flush=True)
        obs,_,done,_=e.step(execute(action,clip))
        torch._assert_async(~term.get_term('solver_fault').any(),'solver')
        done=done.bool()
        torch._assert_async((done==(serial!=tick)).all(),'episode')
        force=term.get_term('assembly_contact_force')
        danger=force|term.get_term('abnormal')|term.get_term('oob')
        y=torch.where(danger,1,2*(~term.get_term('success')).long())
        ids=torch.where(done&(tick<n))[0]
        index=tick[ids]
        data_x[index,0]=init[ids]
        data_x[index,1]=copy[ids]
        meta[index]=torch.stack((rows[ids],age[ids]+1,spot[ids],y[ids],force[ids].long(),cell[rows[ids]]%5),1).int()
        progress+=len(ids)
        if t%500==0 or progress==n:
            print('GATHER',rank,t,count,progress,n,time.monotonic()-start,flush=True)
        if progress==n:break
    assert progress==n and (meta>=0).all() and (meta[:,1]>meta[:,2]).all()
    assert torch.equal(meta[:,0],order) and all(z.isfinite().all() for z in data_x.split(8192))
    assert backend(u,'n')==engine
    x=dict(collector=digest(__file__),bank=BANK,actor=START,screen=sig,rank=rank,seed=seed,
           x=data_x.cpu(),meta=meta.cpu(),engine=engine,repeat=REPEAT,steps=t+1)
    with output.open('xb') as f:torch.save(x,f)
    print('GATHER_SAVED',rank,digest(output),flush=True)


def main():
    base=Path(os.environ['CORE_DIR'])/'evaluate.py'
    assert digest(base)==EVAL and digest(base.with_name('five.py'))==FIVE
    code=program(base.read_text())
    assert code.count('configure_screen(cfg)')==1
    def native(cfg):configure(cfg,'n')
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run,configure_screen=native))


if __name__=='__main__':main()

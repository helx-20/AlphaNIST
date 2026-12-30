"""No-policy short trajectories to isolate early boundary crossings. No training or scoring changes."""
from pathlib import Path
import os,sys
import numpy as np
from case_lift import SAFE,lists,EVAL,FIVE,PREVIOUS,SEEDS,SUMMARY,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N
from case_lift import LANES,INIT,BLOCK,STREAMS,program,digest,COLLECT,MODES
from case_replay import Observer

STEPS=24
ARMS=('saved','raised')
LIFT='96e0944306bff3e4e73505013c551a64faf97f4152fe3391fa43072c1f5004e4'


def motion(env,raw,variant,ix,mode):
    import five,torch
    obs=Observer(raw,ix,'policy')
    try:
        act=torch.zeros(LANES,8,device=raw.device)
        act[:,7]=1. if mode=='open' else -1.
        flag=[]
        for t in range(STEPS):
            env.step(act)
            flag.append(torch.stack([raw.termination_manager.get_term(k) for k in KEYS],1).bool().clone())
        assert obs.i==STEPS
        events=torch.stack(flag).transpose(0,1).cpu()
        # Only the first trial in each lane counts. Re-initiated trials are excluded.
        lengths=torch.where(events.any(2).any(1),events.any(2).int().argmax(1)+1,STEPS)
        valid=torch.arange(STEPS)[None,:]<lengths[:,None]
        flags=events[torch.arange(LANES),lengths-1]
        assert not flags[:,0].any() and not flags[:,-1].any()
        a=obs.meta[:STEPS].transpose(0,1).cpu()[valid].contiguous()
        assert torch.equal(a[:,7:],act.cpu().repeat_interleave(lengths,0))
        return dict(start=obs.initial.cpu(),limit=obs.limit.cpu(),length=lengths,
                    path=obs.frames[:STEPS].transpose(0,1).cpu()[valid].contiguous(),
                    speed=a[:,:7].abs().max(1)[0],y=flags)
    finally:
        five.rates=obs.original


def run(self,torch,TASKS,bank,output,seed):
    env=self.env
    raw=env.unwrapped
    assert raw.num_envs==LANES and int(env.max_episode_length)==375 and seed==STREAMS[0]
    variant=raw.event_manager.get_term_cfg('assembly_variants').func
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    assert acc.state_data.shape==(INIT,72) and acc.state_cell_indices.shape==(INIT,)
    info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    assert info['tasks']==list(TASKS)
    desired=torch.tensor([variant.variant_names.index(t) for t in TASKS],device=env.device).repeat_interleave(BLOCK)
    reset=acc._sampler.reset
    ids=torch.arange(LANES,device=env.device)
    def force(*args,**kw):
        return reset(*args,state_ids=ids,**kw)
    phase=os.environ['MECH_PHASE']
    safe=torch.tensor(SAFE,device=env.device)
    whole=[]
    hashes=[]
    for k,h,b,plans in lists(bank.parents[2],phase):
        hashes.append(h)
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        assert state.dtype==acc.state_data.dtype
        for order,i,slots,use in plans:
            if not k and order!=STREAMS[0]:
                continue
            if phase=='pilot' and k not in (0,1):
                continue
            index=torch.tensor(slots,device=env.device)
            orig=state[index]
            moved=orig.clone()
            moved[:,13:20]=safe
            assert torch.equal(orig[:,:13],moved[:,:13]) and torch.equal(orig[:,20:],moved[:,20:])
            for m in MODES:
                for arm in ARMS:
                    expected=moved if arm=='raised' else orig
                    acc.state_data[:LANES].copy_(expected)
                    acc.state_cell_indices[:LANES].copy_(cells[index])
                    acc._sampler.reset=force
                    try:
                        env.reset()
                    finally:
                        acc._sampler.reset=reset
                    assert torch.equal(acc.sampled_slots,ids)
                    assert torch.equal(acc.state_data[ids],expected)
                    assert torch.equal(acc.state_cell_indices[ids],cells[index])
                    assert torch.equal(variant.variant_ids.long(),desired)
                    assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
                    robot=raw.scene['robot']
                    q=robot.data.joint_pos.torch.clone()
                    torch.manual_seed(order+i+50000)
                    v=motion(env,raw,variant,order+i,m)
                    v.update(group=k,order=order,index=i,mode=m,arm=arm,q=q.cpu(),
                             slot=torch.from_numpy(slots),used=torch.from_numpy(use))
                    print('MOTION_BATCH',k,order,i,m,arm,int(use.sum()),v['y'][v['used']].sum(0).tolist(),flush=True)
                    whole.append(v)
    d=dict(banks=hashes,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,
           steps=STEPS,safe=list(SAFE),flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=whole)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(whole),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case119motion'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    assert digest(BASE/'case_lift.py')==LIFT
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

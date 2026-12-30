"""First controlled action only. All other banks remain read-only. Run no actor."""
from pathlib import Path
import os
from case_motion import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK
from case_motion import STREAMS,program,digest,COLLECT,LIFT,MODES,STEPS,motion

DESIGN='9789618d8a1d9262fceffc1245e61b168f899a934279ab6c8784ad507d83b41e'
MOTION='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'


GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
BANDS=('zero','tip','interior','local','repeat')
REPS=8
SEED=120719


def pattern():
    import torch
    corners=((torch.arange(128)[:,None]>>torch.arange(7))%2).float()*2-1
    gen=torch.quasirandom.SobolEngine(7,scramble=True,seed=SEED)
    inner=gen.draw_base2(8,dtype=torch.float32)*2-1
    # Use the first half of the scrambled sequence for a complete smaller net.
    local=inner[:128]*.1
    empty=torch.zeros(REPS,7)
    samples=torch.cat([empty,corners,inner,local,empty]).reshape(-1,REPS,7)
    types=[0]+[1]*16+[2]*32+[3]*16+[4]
    assert samples.shape==(66,REPS,7) and len(types)==66
    return samples,types


def orders(phase):
    assert phase in ('pilot','formal')
    return (0,1,16,17,48,49,64,65) if phase=='pilot' else range(66)


def expand(u,shift,mode,dest,bound):
    import torch
    assert mode in MODES and shift in (0,3)
    a=torch.zeros(LANES,8,device=bound.device)
    a[:,7]=1. if mode=='open' else -1.
    a[dest,:7]=torch.roll(u,shift,0).to(bound.device).repeat(50,1)*bound
    return a


def probe(env,raw,torch,seed,act):
    import five
    from case_replay import Observer
    from guard import execute,limits
    obs=Observer(raw,seed,'open')
    try:
        sent=execute(act,limits(raw.device,.9))
        assert torch.equal(sent,act)
        env.step(sent)
        y=torch.stack([raw.termination_manager.get_term(k) for k in KEYS],1).bool()
        assert obs.i==1 and y.shape==(LANES,6) and not y[:,-1].any() and not y[:,0].any()
        aux=obs.meta[0].cpu().clone()
        assert torch.equal(aux[:,7:],sent.cpu())
        return dict(start=obs.initial.cpu(),limit=obs.limit.cpu(),post=obs.frames[0].cpu().clone(),
                    aux=aux,y=y.cpu())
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
    path=bank.parents[2]/'case120nudge'/'designa.pt'
    assert digest(path)==DESIGN
    d=torch.load(path,weights_only=True,map_location='cpu')
    b=torch.load(bank,weights_only=True,map_location='cpu')
    assert b['info']==info and d['bank']==BANK and len(d['variants'])==32
    ii,kk=d['ix'],d['lane']
    assert len(ii)==len(kk)==400 and kk.unique().numel()==len(kk)
    cells=b['cells'][d['pad']].clone()
    cells[kk]=d['cells'][ii].to(cells.dtype)
    assert torch.equal(cells%5,torch.arange(LANES)//BLOCK)
    pool=b['state'][d['pad']].clone()
    from guard import limits
    bound=limits(raw.device,.9)
    assert bound.shape==(7,)
    samples,bands=pattern()
    dest=kk[torch.argsort(ii,stable=True)].to(raw.device)
    assert torch.equal(ii[torch.argsort(ii,stable=True)],torch.arange(50).repeat_interleave(REPS))
    pool[kk]=d['states'][0,ii]
    expected=pool.to(env.device)
    for shift in (0,3):
        for i in orders(phase):
            for m in MODES:
                act=expand(samples[i],shift,m,dest,bound)
                acc.state_data[:LANES].copy_(expected)
                acc.state_cell_indices[:LANES].copy_(cells)
                acc._sampler.reset=force
                try:
                    env.reset()
                finally:
                    acc._sampler.reset=reset
                assert torch.equal(acc.sampled_slots,ids)
                assert torch.equal(acc.state_data[ids],expected)
                assert torch.equal(acc.state_cell_indices[ids].cpu(),cells)
                assert torch.equal(variant.variant_ids.long(),desired)
                assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
                robot=raw.scene['robot']
                q=robot.data.joint_pos.torch.clone()
                assert torch.equal(q,expected[:,13:22])
                torch.manual_seed(seed+50000)
                v=probe(env,raw,torch,seed,act)
                v.update(index=i,mode=m,shift=shift,q=q.cpu())
                print('ENVELOPE_BATCH',shift,i,m,len(ii),v['y'][kk].sum(0).tolist(),flush=True)
                whole.append(v)
    d=dict(design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,guard=GUARD,
           levels=BANDS,units=samples,bands=bands,bound=bound.cpu(),flags=list(KEYS),initial=list(INITIAL),
           cols=list(COLS),aux=list(AUX),rows=whole)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(whole),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120envelope'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    assert digest(BASE/'case_lift.py')==LIFT
    assert digest(BASE/'case_motion.py')==MOTION
    assert digest(BASE/'guard.py')==GUARD
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

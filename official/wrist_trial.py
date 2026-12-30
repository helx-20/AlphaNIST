"""Controlled test of changed initial wrist positions. All actions come from the same frozen actor."""
from pathlib import Path
import os
from case_motion import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK
from case_motion import STREAMS,program,digest,COLLECT,LIFT,MODES,STEPS,motion

DESIGN='9789618d8a1d9262fceffc1245e61b168f899a934279ab6c8784ad507d83b41e'
MOTION='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'


GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
CONTROL='05edf3d7439d7206ab7cb67f0be429b71f79b5c3d20f9d0a6c3ee641db36ec8c'
from follow_replay import follow,KEY,MODEL,LEVELS
OBS='5d6a55ed318587a149e37102c87847d7b80a87259bb867f9ab8dcc0f096b4ec7'
DESIGNER='1fef877078eb086b59becabecb411099b60ca3e1a9c6a9283086f51af1c42865'
LEVEL=(0,21,26,3,31)
MULT=8


def stream(d,phase):
    import torch
    assert phase in ('pilot','formal') and LEVELS[0]==1
    assert [tuple(d['variants'][k]) for k in LEVEL]==[('save',0.),('z',3.),('z',4.),('y',-.25),('again',0.)]
    assert torch.equal(d['states'][0],d['states'][31])
    assert len(set(d['names']))==50
    cells=d['cells'].long()
    targets=torch.arange(50).repeat_interleave(MULT)
    reps=4 if phase=='formal' else 1
    for j in range(reps):
        seed=121100+j+(50 if phase=='formal' else 0)
        rng=torch.Generator().manual_seed(seed+100)
        kk=torch.full_like(targets,-1)
        for i in range(5):
            idx=cells[targets]%5==i
            assert idx.sum()<=BLOCK
            kk[idx]=torch.randperm(BLOCK,generator=rng)[:int(idx.sum())]+i*BLOCK
        assert kk.unique().numel()==400 and kk.min()>=0 and kk.max()<LANES
        for k in (LEVEL if phase=='formal' else (0,26,31)):
            yield 'pose',j,k,kk,targets,seed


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
    whole=[]
    path=bank.parents[2]/'case120nudge'/'designa.pt'
    assert digest(path)==DESIGN
    d=torch.load(path,weights_only=True,map_location='cpu')
    b=torch.load(bank,weights_only=True,map_location='cpu')
    assert b['info']==info and d['bank']==BANK and d['designer']==DESIGNER and len(d['names'])==50
    model=bank.parents[2]/'sevenScale97'/KEY/'model_100000.pt'
    assert digest(model)==MODEL
    actor=self.alg.actor
    actor.load_state_dict(torch.load(model,map_location=env.device,weights_only=False)['actor_state_dict'])
    actor.eval()
    for tag,j,k,kk,ix,draw in stream(d,phase):
        cells=b['cells'][d['pad']].clone()
        cells[kk]=d['cells'][ix].to(cells.dtype)
        assert torch.equal(cells%5,torch.arange(LANES)//BLOCK)
        pool=b['state'][d['pad']].clone()
        pool[kk]=d['states'][k,ix]
        expected=pool.to(env.device)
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
        q=raw.scene['robot'].data.joint_pos.torch.clone()
        assert torch.equal(q,expected[:,13:22])
        torch.manual_seed(draw+50000)
        v=follow(env,raw,actor,'scale',0,draw,kk.to(env.device))
        v.update(tag=tag,rep=j,k=k,seed=draw,lanes=kk,q=q.cpu()[kk])
        print('WRIST_BATCH',tag,j,k,draw,len(kk),v['y'].sum(0).tolist(),flush=True)
        whole.append(v)
    d=dict(design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,guard=GUARD,
           control=CONTROL,model=MODEL,observer=OBS,flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=whole)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(whole),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120wrist'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    assert digest(BASE/'case_lift.py')==LIFT
    assert digest(BASE/'case_motion.py')==MOTION
    assert digest(BASE/'guard.py')==GUARD
    assert digest(BASE/'envelope_replay.py')==CONTROL
    assert digest(BASE/'follow_replay.py')==OBS and digest(BASE/'nudge_design.py')==DESIGNER
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

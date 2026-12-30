"""Whole-bank intervention audit. Actor, reward, tasks and end criteria stay frozen."""
from pathlib import Path
import os
from case_motion import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK
from case_motion import STREAMS,program,digest,COLLECT,LIFT,MODES,STEPS,motion

from case_lift import draw,SEEDS
from case_replay import MODEL,Observer
import json,hashlib
DESIGN='3ad87fd0d73147e0915a12a5dfce3084467cdbfaa76050340b931f60d9482802'
MOTION='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'
GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
from follow_replay import KEY,follow,LEVELS
OBSERVER='5d6a55ed318587a149e37102c87847d7b80a87259bb867f9ab8dcc0f096b4ec7'


def panel(root,phase):
    import torch
    assert phase in ('pilot','formal')
    file=BASE/'tapeDesign120.json'
    assert digest(file)==DESIGN
    a=json.loads(file.read_bytes())
    assert a['model']==MODEL and a['source']==READER and len(a['records'])==40
    for j,seed in enumerate(SEEDS):
        if j*8>=scheduled(phase):
            break
        bank=root/'fiveBanks'/str(seed)/'bank.pt'
        sig=digest(bank)
        b=torch.load(bank,weights_only=True,map_location='cpu')
        assert b['state'].shape==(INIT,72) and b['cells'].shape==(INIT,)
        for i in range(min(8,scheduled(phase)-j*8)):
            src=a['records'][8*j+i]
            assert src['order']==j and src['group']==i and src['proof']['bank']==sig
            f=root/'case119cpolicy'/str(seed)/f'{seed+i}.pt'
            assert digest(f)==src['proof']['data']
            doc=torch.load(f,weights_only=True,map_location='cpu')
            assert doc['collector']==READER and doc['model']==MODEL
            slots=torch.tensor(doc['row']['slots'])
            assert torch.equal(slots,torch.from_numpy(draw(b['cells'],seed+i)))
            assert doc['seed']==seed+i and doc['row']['lane']==list(range(LANES))
            yield b,sig,seed,i,slots


def mode(j):
    return (0,2,4) if j%2==0 else (0,4,2)


def scheduled(phase):
    assert phase in ('pilot','formal')
    return 2 if phase=='pilot' else 40


def coefficients(raw):
    import warp as wp
    backend=raw.sim.backend_manager.backend
    geom=wp.to_torch(backend.solver.mjw_model.geom_friction).clone()
    assert geom.ndim==3 and geom.shape[0]==LANES and geom.shape[-1]==3
    assert geom.isfinite().all()
    return geom.cpu()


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
    phase=os.environ['MECH_PHASE']
    rows=[]
    root=bank.parents[2]
    model=root/'sevenScale97'/KEY/'model_100000.pt'
    assert digest(model)==MODEL and LEVELS==(1.,.9,.5,0.,1.)
    actor=self.alg.actor
    actor.load_state_dict(torch.load(model,map_location=env.device,weights_only=False)['actor_state_dict'])
    actor.eval()
    kk=torch.arange(LANES,device=env.device)
    for j,(b,sig,seed,i,src) in enumerate(panel(root,phase)):
        draw=(121500 if phase=='pilot' else 121600)+j
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        for m in mode(j):
            acc.state_data.copy_(state)
            acc.state_cell_indices.copy_(cells)
            slots=src.to(env.device)
            assert torch.equal(cells[slots]%5,torch.arange(LANES,device=env.device)//BLOCK)
            def force(*args,**kw):
                return reset(*args,state_ids=slots,**kw)
            acc._sampler.reset=force
            try:
                env.reset()
            finally:
                acc._sampler.reset=reset
            assert torch.equal(acc.sampled_slots,slots)
            assert torch.equal(acc.state_data[slots],state[slots])
            assert torch.equal(variant.variant_ids.long(),desired)
            assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
            q=raw.scene['robot'].data.joint_pos.torch.clone()
            assert torch.equal(q,state[slots,13:22])
            mu=coefficients(raw)
            torch.manual_seed(draw+50000)
            v=follow(env,raw,actor,'scale',m,draw,kk)
            assert torch.equal(mu,coefficients(raw))
            if m!=0:
                assert torch.equal(mu,rows[-1]['friction']) and v['noise']==rows[-1]['noise']
            v.update(seed=seed+i,block=seed,m=m,slots=src,q=q.cpu(),bank=sig,friction=mu,draw=draw)
            print('EASE_BATCH',j,seed,i,m,len(v['path']),v['y'].sum(0).tolist(),flush=True)
            rows.append(v)
            # Observer stores a bound method referencing itself and its device buffers.
            import gc
            gc.collect()
    assert len(rows)==3*scheduled(phase)
    d=dict(model=MODEL,observer=OBSERVER,design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,guard=GUARD,
           flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=rows)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120ease'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    assert digest(BASE/'case_mechanics.py')==COLLECT
    assert digest(BASE/'case_lift.py')==LIFT
    assert digest(BASE/'case_motion.py')==MOTION
    assert digest(BASE/'guard.py')==GUARD
    assert digest(BASE/'follow_replay.py')==OBSERVER
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

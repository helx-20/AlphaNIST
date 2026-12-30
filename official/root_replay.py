"""Diagnostic only. Check local coordinates and common translations under the native solver coefficients."""
from pathlib import Path
import os
from case_motion import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK
from case_motion import STREAMS,program,digest,COLLECT,LIFT,MODES,STEPS,motion

DESIGN='f575884b828c5e49f78eca48b55009f74af151b55bff7a7f898937367cc9b9e3'
MOTION='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'


GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
from envelope_replay import probe
CONTROL='05edf3d7439d7206ab7cb67f0be429b71f79b5c3d20f9d0a6c3ee641db36ec8c'
ROOT=(0,31,45,59)
UNIT=131072
ITEMS=('native','arm','objects','grid','x0','x1','y0','y1','again','restore')
PIN='ac30e9987d78b2ddb3f7d21b1413029734fea8488009b148f865ea08b35a16f0'


def choose(phase):
    assert phase in ('pilot','formal')
    return ((0,5) if phase=='pilot' else range(6)),range(len(ITEMS))


def positions(torch,x,item):
    assert x.ndim==2 and x.shape[1]==72 and x.dtype==torch.float32 and 0<=item<10
    y=x.clone()
    if item not in (0,9):
        for j in ROOT:
            if (item==1 and j>0) or (item==2 and j==0):
                continue
            y[:,j:j+3]=(x[:,j:j+3]*UNIT).round()/UNIT
            if 4<=item<=7:
                y[:,j+(item-4)//2]+=(1 if item%2 else -1)/UNIT
    return y


def launch(raw,torch,kk):
    import hashlib
    import warp as wp
    from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state
    solver=raw.sim.backend_manager.backend.solver
    lanes=kk.to(raw.device)
    org=raw.scene.env_origins
    xyz=getattr(org,'torch',org)[lanes].clone()
    def read():
        geom=wp.to_torch(solver.mjw_model.geom_friction).cpu().clone()
        assert geom.shape==(LANES,14,3)
        assert hashlib.sha256(geom.numpy().tobytes()).hexdigest()==PIN
        return geom
    base=dict(origins=xyz.cpu(),geom=read())
    print('ROOT_GRID',xyz.unique(dim=0).shape[0],float(xyz.abs().max()),flush=True)
    def check(acc):
        xs=get_reset_state(raw,lanes,acc.reset_assets,is_relative=True)
        ws=get_reset_state(raw,lanes,acc.reset_assets,is_relative=False)
        assert torch.equal(read(),base['geom'])
        return dict(relative=xs.cpu(),absolute=ws.cpu())
    return base,read,check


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
    path=bank.parents[2]/'case120switch'/'designa.pt'
    assert digest(path)==DESIGN
    d=torch.load(path,weights_only=True,map_location='cpu')
    b=torch.load(bank,weights_only=True,map_location='cpu')
    assert b['info']==info and d['design']=='9d1c51ecc9ebc9ad9e1b5a05375ca9bd1508eabaf886e011c1c72f4315970ca9' and len(d['labels'])==64
    choice,treat=choose(phase)
    kk=d['lanes'].flatten()
    assert kk.unique().numel()==kk.numel()==160 and int(d['active'].sum())==64
    key=d['groups'][:,0].repeat_interleave(8)
    cells=b['cells'][d['pad']].clone()
    cells[kk]=d['cells'][key].to(cells.dtype)
    assert torch.equal(cells%5,torch.arange(LANES)//BLOCK)
    pool=b['state'][d['pad']].clone()
    base,read,check=launch(raw,torch,kk)
    for i in choice:
        idx=d['groups'][:,i].repeat_interleave(8)
        assert torch.equal(d['cells'][key],d['cells'][idx])
        for item in treat:
            act=torch.zeros((LANES,8),dtype=pool.dtype)
            act[:,7]=1.
            act[kk]=d['actions'][idx]
            act=act.to(env.device)
            pool[kk]=positions(torch,d['states'][0,idx],item)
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
            robot=raw.scene['robot']
            q=robot.data.joint_pos.torch.clone()
            assert torch.equal(q,expected[:,13:22])
            torch.manual_seed(seed+50000)
            aux=check(acc)
            v=probe(env,raw,torch,seed,act)
            assert torch.equal(read(),base["geom"])
            v.update(index=i,mode=ITEMS[item],q=q.cpu(),**aux)
            print('ROOT_BATCH',i,ITEMS[item],int(d['active'][:,i].sum()),v['y'][kk].sum(0).tolist(),flush=True)
            whole.append(v)
    d=dict(design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,guard=GUARD,
           control=CONTROL,flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=whole,base=base)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(whole),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120root'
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
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

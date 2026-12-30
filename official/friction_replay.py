"""Diagnostic only. Cross stored-action replays with the recorded, pre-reset startup friction assignments."""
from pathlib import Path
import os
from case_motion import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK
from case_motion import STREAMS,program,digest,COLLECT,LIFT,MODES,STEPS,motion

DESIGN='f575884b828c5e49f78eca48b55009f74af151b55bff7a7f898937367cc9b9e3'
MOTION='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'


GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
from envelope_replay import probe
CONTROL='05edf3d7439d7206ab7cb67f0be429b71f79b5c3d20f9d0a6c3ee641db36ec8c'
REFERENCE='06073e59d7ec2603bd0c7e26bf6323fd147e6f787240cff84bf92d9837e11e12'
PARAMS=('held_asset_material','fixed_asset_material','robot_material')
ROOT=(0,31,45,59)
UNIT=131072
ITEMS=tuple([f'forward{j}' for j in range(8)]+[f'reverse{j}' for j in reversed(range(8))]+
            ['low','mid','high','rounded','restore','native'])


def choose(phase):
    assert phase in ('pilot','formal')
    if phase=='pilot':
        return (0,5),(21,0,1,14,15,16,17,18,19,20)
    return range(6),(21,*range(21))


def positions(torch,x,item):
    y=x.clone()
    if item==19:
        for j in ROOT:
            y[:,j:j+3]=(x[:,j:j+3]*UNIT).round()/UNIT
    return y


def use(orig,item):
    if item<16:
        n=item if item<8 else 15-item
        return orig.roll(-n,dims=1)
    if item in (20,21):
        return orig.new_full(orig.shape,.75)
    return orig.new_full(orig.shape,(.4,.7,1.,.7)[item-16])


def launch(raw,torch,kk,ref):
    import warp as wp
    from newton import ModelFlags
    from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state
    manager=raw.sim.backend_manager
    core=manager.backend
    solver=core.solver
    lanes=kk.to(raw.device)
    assert digest(ref)==REFERENCE
    picked=torch.load(ref,map_location='cpu',weights_only=True)
    expected=picked['base']
    mapping=wp.to_torch(solver.mjc_geom_to_newton_shape).cpu().long()
    assert torch.equal(expected['binding'],mapping)
    original={}
    targets={}
    for k in PARAMS:
        cfg=raw.event_manager.get_term_cfg(k)
        term=getattr(cfg.func,'_impl',cfg.func)
        assert term.asset is raw.scene[cfg.params['asset_cfg'].name] and term._newton_manager is manager
        assert cfg.mode=='startup'
        idx=term._shape_indices.to(raw.device)
        mu=wp.to_torch(term._friction_binding)
        assert mu.ndim==2 and mu.shape[0]==LANES and len(idx)
        targets[k]=mu,idx
        vals=mu[lanes[:,None],idx].clone().reshape(-1,8,len(idx))
        assert vals.shape[:2]==(20,8)
        print('MAT_BIND',k,tuple(mu.shape),len(idx),vals.min().item(),vals.max().item(),flush=True)
        assert (vals==.75).all()
        saved=picked['history'][PARAMS.index(k)][1]
        assert saved['asset']==cfg.params['asset_cfg'].name
        assert torch.equal(expected['coefficients'][PARAMS.index(k)]['map'],saved['map'])
        sel=saved['selected'][kk].reshape(20,8,len(idx)).to(raw.device)
        if k==PARAMS[2]:
            assert (sel==.75).all()
        else:
            loc=13-PARAMS.index(k)
            assert torch.equal(mapping[:,loc,None],saved['map'])
            assert ((sel>=.4)&(sel<=1)).all() and (sel.std(1)>0).all()
        original[k]=sel
    org=raw.scene.env_origins
    xyz=getattr(org,'torch',org)[lanes].clone()
    geom=wp.to_torch(solver.mjw_model.geom_friction)
    print('MAT_GEOM',tuple(geom.shape),xyz.abs().max().item(),flush=True)
    assert geom.ndim==3 and geom.shape[0]==LANES and geom.shape[-1]==3
    assert torch.equal(geom.cpu(),expected['materials'])
    before=geom[lanes,:,0].clone()
    base={k:v.cpu() for k,v in original.items()}
    base.update(origins=xyz.cpu(),geom=before.cpu())
    def live():
        return wp.to_torch(solver.mjw_model.geom_friction)[lanes,:,0].clone()
    def change(item):
        core.notify_model_changes()
        assert torch.equal(live(),before)
        if item in (20,21):
            return
        for k in PARAMS[:2]:
            mu,idx=targets[k]
            mu[lanes[:,None],idx]=use(original[k],item).flatten(0,1)
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        core.notify_model_changes()
    def check(item,acc):
        xs=get_reset_state(raw,lanes,acc.reset_assets,is_relative=True)
        current=wp.to_torch(solver.mjw_model.geom_friction)[lanes,:,0].clone()
        assert current.shape==before.shape and current.isfinite().all()
        if item in (20,21):
            assert torch.equal(before,current)
        for k in PARAMS:
            mu,idx=targets[k]
            goal=(original[k] if k==PARAMS[2] else use(original[k],item)).flatten(0,1)
            assert torch.equal(mu[lanes[:,None],idx],goal)
            col=[13] if k==PARAMS[0] else [12] if k==PARAMS[1] else [9,10,11]
            assert torch.equal(current[:,col],goal)
        assert torch.equal(current[:,:12],before[:,:12])
        return dict(relative=xs.cpu(),geom=current.cpu())
    return base,change,check,live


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
    ref=bank.parents[2]/'case120matter'/'pilota.pt'
    base,change,check,live=launch(raw,torch,kk,ref)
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
            change(item)
            aux=check(item,acc)
            v=probe(env,raw,torch,seed,act)
            v.update(after_mu=live().cpu(),index=i,mode=ITEMS[item],q=q.cpu(),**aux)
            print('FRICTION_BATCH',i,ITEMS[item],int(d['active'][:,i].sum()),v['y'][kk].sum(0).tolist(),flush=True)
            whole.append(v)
    d=dict(reference=REFERENCE,design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,guard=GUARD,
           control=CONTROL,flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=whole,base=base)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(whole),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120friction'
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

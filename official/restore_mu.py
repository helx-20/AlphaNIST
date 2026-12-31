"""Isolated closed-loop check. Reapply archived material draws after reset, with two runs per condition."""
from pathlib import Path
import os,hashlib
from ease_replay import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,INITIAL,COLS,AUX,BANK,N,LANES,INIT,BLOCK
from ease_replay import STREAMS,program,digest,COLLECT,LIFT,MODEL,DESIGN,MOTION,GUARD,KEY,LEVELS,OBSERVER
from ease_replay import panel,scheduled,follow,coefficients

PLAN='d78d98debb866a8701ed0bea98baeb7d191ab527b9458a4582547dcf22d77fd2'
SOURCE='5a89372ebd3cac0ab4905fb8492d7bde58269789fb6f77a531c2b33a76eabdda'
MATERIAL='ac30e9987d78b2ddb3f7d21b1413029734fea8488009b148f865ea08b35a16f0'
REFERENCE='06073e59d7ec2603bd0c7e26bf6323fd147e6f787240cff84bf92d9837e11e12'
WIDTH=LANES


def mode(j):
    # 0 and 1 are nominal. 2 and 3 use the archived material.
    return (0,2,3,1) if j%2==0 else (2,0,1,3)


def prior(root,torch):
    ref=root/'case120matter'/'pilota.pt'
    assert digest(ref)==REFERENCE
    h=torch.load(ref,weights_only=True,map_location='cpu')
    a,b=[h['history'][i][1] for i in range(2)]
    assert (a['asset'],b['asset'])==('held_asset','fixed_asset')
    z=torch.cat((a['selected'],b['selected']),dim=1)
    assert z.shape==(WIDTH,2) and z.dtype==torch.float32 and ((z>=.4)&(z<=1)).all() and (z.std(0)>.1).all()
    indices=torch.cat((a['map'],b['map']),dim=1)
    assert indices.shape==(WIDTH,2) and indices.unique().numel()==2*WIDTH
    return z,indices


def material(raw,torch,reference):
    import warp as wp
    from newton import ModelFlags
    manager=raw.sim.backend_manager
    core=manager.backend
    model=core.model
    bind=wp.to_torch(core.solver.mjc_geom_to_newton_shape).long()
    worlds=wp.to_torch(model.shape_world)
    rows=torch.where(worlds>=0)[0].reshape(WIDTH,13)
    assert torch.equal(worlds[rows],torch.arange(WIDTH,device=raw.device)[:,None].expand_as(rows))
    fields=wp.to_torch(model.shape_material_mu)
    geom=wp.to_torch(core.solver.mjw_model.geom_friction)
    assert geom.shape==(WIDTH,14,3) and bind.shape==(WIDTH,14)
    assert torch.equal(rows[:,-2:],bind[:,[12,13]])
    pick=bind[:,[13,12]]
    for j,key in enumerate(('held_asset_material','fixed_asset_material')):
        op=raw.event_manager.get_term_cfg(key).func
        term=getattr(op,'_impl',op)
        target=wp.to_torch(term._friction_binding)
        idx=term._shape_indices
        assert len(idx)==1 and target.shape[0]==WIDTH
        addr=target.data_ptr()+target.element_size()*target.stride(1)*int(idx[0])
        offset=(addr-fields.data_ptr())//fields.element_size()
        assert torch.equal(pick[:,j],offset+target.stride(0)*torch.arange(WIDTH,device=raw.device))
    assert torch.equal(reference,pick.cpu())
    def get():
        return torch.stack((fields[pick],geom[:,[13,12],0]),dim=1)
    def write(goal):
        core.notify_model_changes()
        original=coefficients(raw)
        assert hashlib.sha256(original.numpy().tobytes()).hexdigest()==MATERIAL and (get()==.75).all()
        fields[pick]=goal
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        core.notify_model_changes()
        after=coefficients(raw)
        expected=original.clone()
        expected[:,[13,12],0]=goal.cpu()
        assert torch.equal(after,expected) and torch.equal(get(),goal[:,None].expand(-1,2,-1))
        return after
    return get,write


class Monitor:
    def __init__(self,env,get,goal,torch):
        self.device=env.device
        self.get_observations=env.get_observations
        self.env,self.get,self.goal=env,get,goal
        self.inside=torch.ones(WIDTH,dtype=torch.bool,device=self.device)
        self.live=[]
        self.mismatch=[]

    def step(self,command):
        actual=self.get()
        self.live.append(self.inside.sum())
        self.mismatch.append(((actual!=self.goal[:,None])&self.inside[:,None,None]).sum(0))
        out=self.env.step(command)
        term=out[2].bool().reshape(-1)
        assert term.shape==self.inside.shape
        self.inside=self.inside&~term
        return out

    def checked(self,torch,n):
        counts=torch.stack(self.live).cpu()
        errors=torch.stack(self.mismatch).cpu()
        assert counts.shape==(375,) and errors.shape==(375,2,2)
        assert not errors.any() and not self.inside.any()
        assert torch.equal(counts,(n[:,None]>torch.arange(375)).sum(0))
        return dict(live=counts,mismatch=errors)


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
    startup,index=prior(root,torch)
    get,write=material(raw,torch,index)
    startup=startup.to(raw.device)
    control=torch.full_like(startup,.75)
    for j,(b,sig,seed,i,src) in enumerate(panel(root,phase)):
        draw=(127500 if phase=='pilot' else 127600)+j
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        for call,m in enumerate(mode(j)):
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
            goal=startup if m>=2 else control
            mu=write(goal)
            watch=Monitor(env,get,goal,torch)
            torch.manual_seed(draw+50000)
            v=follow(watch,raw,actor,'scale',0,draw,kk)
            v.update(**watch.checked(torch,v['length']))
            if call:
                assert v['noise']==rows[-1]['noise'] and torch.equal(v['raw'],rows[-1]['raw'])
            del watch
            v.update(seed=seed+i,block=seed,m=m,slots=src,q=q.cpu(),bank=sig,friction=mu,draw=draw)
            print('RESTORE_BATCH',j,seed,i,m,len(v['path']),v['y'].sum(0).tolist(),flush=True)
            rows.append(v)
            # Observer stores a bound method referencing itself and its device buffers.
            import gc
            gc.collect()
    assert len(rows)==4*scheduled(phase)
    d=dict(plan=PLAN,reference=REFERENCE,previous=SOURCE,model=MODEL,observer=OBSERVER,design=DESIGN,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,guard=GUARD,
           flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=rows)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(rows),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120restore'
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
    assert digest(BASE/'RESTORE_MU_PLAN_CN.md')==PLAN and digest(BASE/'ease_replay.py')==SOURCE
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()

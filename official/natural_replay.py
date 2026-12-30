"""Test whether consecutive automatic resets select material values on the affected lanes."""
from pathlib import Path
import os
from case_motion import EVAL,FIVE,PREVIOUS,BASE,READER,KEYS,BANK
from case_motion import program,digest,COLLECT,LIFT
from case_replay import MODEL
MOTION='6e0349b663877e3ee5395213a56195a71ace40fce21f97c1e543b652ec281713'
GUARD='523566090bb2a6c50d38f367e45e9911a798cd98e56e71387c1d48e3f3348e41'
from follow_replay import KEY
OBSERVER='5d6a55ed318587a149e37102c87847d7b80a87259bb867f9ab8dcc0f096b4ec7'


WIDTH=4096
HORIZON=350
SENTINEL=(.4375,.9375)
BASELINE='aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'


def material(raw,torch):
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
    def tensors():
        return fields[rows].cpu(),geom.cpu()
    def get():
        return torch.stack((fields[pick],geom[:,[13,12],0]),dim=1)
    stamp=torch.tensor(SENTINEL,device=raw.device)
    def write():
        fields[pick]=stamp.expand_as(pick)
        manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        core.notify_model_changes()
    return tensors,get,write


def install(cfg,torch,bank):
    # Match pool_runtime.install_bank, before sampler and success monitor construction.
    assert int(cfg.scene.num_envs)==WIDTH
    typ=cfg.events.reset_strategies.func
    pre=typ._precollect
    def collect(self,env,reset_term):
        pre(self,env,reset_term)
        assert self.success_monitor is None and self._sampler is None and not self.precollecting_phase
        assert self.state_data.shape==(8192,72) and env.num_envs==WIDTH
        assert digest(bank)==BANK
        lib=torch.load(bank,map_location='cpu',weights_only=True)
        assert lib['state'].shape==(262144,72) and lib['cells'].shape==(262144,)
        assert lib['cells'].min()>=0 and lib['cells'].max()<self._num_cells
        self.state_data=lib['state'].to(env.device)
        self.state_cell_indices=lib['cells'].to(env.device)
        self._state_target_size=len(lib['cells'])
        typ._precollect=pre
    typ._precollect=collect


def run(self,torch,TASKS,bank,output,seed):
    from guard import execute,limits
    from hashlib import sha256
    env=self.env
    raw=env.unwrapped
    assert raw.num_envs==WIDTH and int(env.max_episode_length)==HORIZON
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    variant=raw.event_manager.get_term_cfg('assembly_variants').func
    lib=torch.load(bank,weights_only=True,map_location='cpu')
    assert acc.state_data.shape==lib['state'].shape and acc.state_cell_indices.shape==lib['cells'].shape
    assert list(acc.variant_names)==lib['info']['tasks']==list(TASKS)
    tensors,get,write=material(raw,torch)
    start=tensors()
    for i,k in enumerate(('mu','friction')):
        assert torch.equal(start[i],lib['materials'][0][k])
    stamp=sha256(b''.join(t.numpy().tobytes() for t in start)).hexdigest()
    assert stamp==BASELINE
    root=bank.parents[2]
    f=root/'sevenScale97'/KEY/'model_100000.pt'
    assert digest(f)==MODEL
    actor=self.alg.actor
    actor.load_state_dict(torch.load(f,map_location=env.device,weights_only=False)['actor_state_dict'])
    actor.eval()
    cap=limits(raw.device,.9)
    gen=torch.Generator().manual_seed(120486)
    slots=torch.randperm(len(lib['cells']),generator=gen)[:WIDTH].to(raw.device)
    phase=os.environ['MECH_PHASE']
    assert phase in ('pilot','formal')
    n=HORIZON if phase=='formal' else 16
    result=[]
    reset=acc._sampler.reset
    def force(*a,**kw):
        return reset(*a,state_ids=slots,**kw)
    for marker in (False,True):
        assert torch.equal(acc.state_data.cpu(),lib['state'])
        assert torch.equal(acc.state_cell_indices.cpu(),lib['cells'])
        acc._sampler.reset=force
        torch.manual_seed(seed+70000)
        try:
            env.reset()
        finally:
            acc._sampler.reset=reset
        assert torch.equal(acc.sampled_slots,slots)
        assert not raw.episode_length_buf.any()
        assert all(torch.equal(a,b) for a,b in zip(start,tensors(),strict=True))
        ages=[raw.episode_length_buf.clone()]
        types=[variant.variant_ids.clone()]
        flags=[]
        done=[]
        pre=[]
        post=[]
        obs=env.get_observations()
        for i in range(n):
            if marker:
                write()
            pre.append(get())
            actor(obs,stochastic_output=True)
            cmd=execute(actor.output_mean+actor.output_std*torch.randn_like(actor.output_mean),cap)
            obs,_,end,_=env.step(cmd)
            done.append(end.bool().clone())
            flags.append(torch.stack([raw.termination_manager.get_term(k) for k in KEYS],1).bool())
            post.append(get())
            ages.append(raw.episode_length_buf.clone())
            types.append(variant.variant_ids.clone())
        def store(x):
            return torch.stack(x).cpu()
        data=dict(ages=store(ages),mesh=store(types),end=store(done),events=store(flags),before=store(pre),
                  after=store(post),marker=marker)
        result.append(data)
        print('AUTO_TRACK',int(marker),n,int(data['end'].sum()),int(data['end'].any(0).sum()),flush=True)
    doc=dict(source=digest(Path(__file__)),guard=GUARD,five=FIVE,model=MODEL,bank=BANK,
             slots=slots.cpu(),materials=stamp,markers=list(SENTINEL),phase=phase,stages=result,flags=list(KEYS))
    with output.open('xb') as file:
        torch.save(doc,file)
    print('MECH_SAVED',phase,len(result),digest(output),flush=True)


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case120natural'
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
    match='    return make(task, **kwargs)'
    assert code.count(match)==1
    code=code.replace(match,'        install(cfg,torch,Path(mixed))\n'+match)
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run,install=install))


if __name__=='__main__':
    main()

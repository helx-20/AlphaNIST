"""Cross-task transfer using the native variant selector for both assembly pieces."""
import torch


def rows_by_world(worlds,n):
    """Contiguous world rows may be preceded/followed by global bodies or shapes."""
    ix=torch.where(worlds>=0)[0]
    assert len(ix)>0 and len(ix)%n==0
    start=int(ix[0])
    assert int(ix[-1])==start+len(ix)-1
    assert torch.equal(worlds[ix].view(n,-1),torch.arange(n,device=ix.device)[:,None].expand(n,len(ix)//n))
    return slice(start,start+len(ix))


def physics(raw):
    import warp as wp
    backend=raw.sim.backend_manager.backend
    n=raw.num_envs
    out={}
    m=backend.model
    for group,keys in (('shape',('source_ptr','type','scale','flags','material_mu')),
                       ('body',('variant','mass','com','inertia'))):
        idx=rows_by_world(wp.to_torch(getattr(m,group+'_world')),n)
        for label in keys:
            name=group+'_'+label
            t=wp.to_torch(getattr(m,name))
            if label=='source_ptr':
                t=t.view(torch.int64)
            out[name]=t[idx].view(n,-1)
    # This solver consumes Newton contacts. MuJoCo's static geom_dataid is shared.
    assert backend.solver._use_mujoco_contacts is False
    assert backend.solver_ops.uses_collision_pipeline() and backend.collision_pipeline is not None
    assert backend.solver.mjw_model.geom_dataid.shape[0]==1
    for name in ('geom_size','geom_pos','geom_quat','body_mass','body_inertia',
                 'body_ipos','body_iquat','geom_friction'):
        a=wp.to_torch(getattr(backend.solver.mjw_model,name))
        assert a.shape[0]==n,(name,a.shape)
        out['solver_'+name]=a.view(n,-1)
    return out


def lanes(raw,acc):
    yield raw.episode_length_buf
    yield acc.sampled_slots
    yield acc.sampled_cells
    yield acc._sampler.state_ids.torch
    yield acc._sampler.indices.torch
    yield raw.action_manager.action
    yield raw.action_manager.prev_action
    for h in raw.observation_manager._group_obs_term_history_buffer.values():
        for b in h.values():
            yield b._num_pushes
            yield b._buffer.transpose(0,1) if b._stack_dim_internal is None else b._buffer


class MixedClone:
    def __init__(self,raw):
        from clone_state import Clone
        from five import TASKS
        self.base=Clone(raw)
        self.raw=raw
        self.acc=self.base.acc
        self.var=raw.event_manager.get_term_cfg('assembly_variants').func
        self.ids=torch.tensor([self.var.variant_names.index(k) for k in TASKS],device=raw.device)
        self.model=physics(raw)
        self.warm=self.base.warm
        self.mu=self.base.mu
        self.friction=self.base.friction
        self.parts=list(self.model)
        self.calls=0

    def verify(self,s,d,obs):
        a=self.acc
        slots=a.sampled_slots[d]
        torch._assert_async(((slots>=0)&(slots<len(a.state_cell_indices))).all(),'invalid copied slot')
        mesh=self.ids[a.sampled_cells[s]%5]
        for ids in (self.var.variant_ids,self.var.held_asset.mesh_variant_ids.torch):
            torch._assert_async(((ids[s]==mesh)&(ids[d]==mesh)).all(),'wrong post-transfer variant')
        torch._assert_async(((a.sampled_slots[d]==a._sampler.indices.torch[d])&
                             (a.sampled_slots[d]==a._sampler.state_ids.torch[d])&
                             (a.state_cell_indices[a.sampled_slots[d]]==a.sampled_cells[d])).all(),
                            'source slot, sampler and cell disagree')
        for name,x in self.model.items():
            torch._assert_async((x[s]==x[d]).all(),'source physics mismatch '+name)
        for x in (*lanes(self.raw,a),self.warm,*obs.values()):
            torch._assert_async((x[d]==x[s]).all(),'history, warm start or observation mismatch')

    def copy(self,s,d,obs):
        from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state,set_reset_state
        raw=self.raw
        a=self.acc
        # Read sources before any world is rewritten. Some sources have three destinations.
        state=get_reset_state(raw,s,a.reset_assets,True)
        mu=self.mu[s]
        friction=self.friction[s]
        warm=self.warm[s]
        set_reset_state(raw,state,d,a.reset_assets,True)
        # Selecting variants rewrites material rows. The backend is notified at forward().
        self.mu[d]=mu
        raw.scene.write_data_to_sim()
        raw.sim.forward()
        self.friction[d]=friction
        self.warm[d]=warm
        for x in (*lanes(raw,a),*obs.values()):
            x[d]=x[s]
        self.verify(s,d,obs)
        self.calls+=1

    def restore(self,done):
        self.base.restore(done)

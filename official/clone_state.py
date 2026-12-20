"""NIST same-task state transfer between parallel environments."""
import torch
import warp as wp
from isaaclab_tasks.contrib.nist.utils.reset_state import get_reset_state,set_reset_state

class Clone:
    def __init__(self,raw,debug=False):
        self.debug=debug
        self.raw=raw
        self.acc=raw.event_manager.get_term_cfg('reset_strategies').func
        solver=raw.sim.backend_manager.backend.solver
        self.friction=wp.to_torch(solver.mjw_model.geom_friction)
        self.warm=wp.to_torch(solver.mjw_data.qacc_warmstart)
        model=raw.sim.backend_manager.backend.model
        worlds=wp.to_torch(model.shape_world)
        idx=torch.where(worlds>=0)[0]
        assert torch.equal(worlds[idx].view(raw.num_envs,-1),torch.arange(raw.num_envs,device=idx.device)[:,None].expand(raw.num_envs,idx.numel()//raw.num_envs))
        start=int(idx[0])
        assert int(idx[-1])-start+1==len(idx)
        self.mu=wp.to_torch(model.shape_material_mu)[start:start+len(idx)].view(raw.num_envs,-1)
        print('MODEL',self.friction.shape,self.warm.shape,self.mu.shape,flush=True)
        print('HISTORY',[(g,k,b._buffer.shape,b._stack_dim_internal) for g,h in raw.observation_manager._group_obs_term_history_buffer.items() for k,b in h.items()],flush=True)
        assert self.warm.shape[0]==self.friction.shape[0]==raw.num_envs
        self.orig_mu=self.mu.clone()
        self.orig_friction=self.friction.clone()

    def check(self,s,d):
        print('FRICTION', (self.mu[s]-self.mu[d]).abs().max().item(),(self.friction[s]-self.friction[d]).abs().max().item(),flush=True)

    def copy(self,s,d,obs):
        raw=self.raw
        acc=self.acc
        assert torch.equal(acc.sampled_cells[s]%5,acc.sampled_cells[d]%5)
        state=get_reset_state(raw,s,acc.reset_assets,True)
        warm=self.warm[s].clone()
        self.mu[d]=self.mu[s]
        self.friction[d]=self.friction[s]
        set_reset_state(raw,state,d,acc.reset_assets,True)
        raw.scene.write_data_to_sim()
        raw.sim.forward()
        self.warm[d]=warm
        for x in (raw.episode_length_buf,acc.sampled_slots,acc.sampled_cells,acc._sampler.state_ids.torch,
                  raw.action_manager.action,raw.action_manager.prev_action):
            x[d]=x[s]
        for h in raw.observation_manager._group_obs_term_history_buffer.values():
            for b in h.values():
                b._num_pushes[d]=b._num_pushes[s]
                if b._stack_dim_internal is None:
                    b._buffer[:,d]=b._buffer[:,s]
                else:
                    b._buffer[d]=b._buffer[s]
        for x in obs.values():
            x[d]=x[s]
        if not self.debug:
            return
        err=(state-get_reset_state(raw,d,acc.reset_assets,True)).abs()
        print('COPYERR',err.max().item(),flush=True)
        self.check(s,d)

    def restore(self,done):
        for dst,orig in [(self.mu,self.orig_mu),(self.friction,self.orig_friction)]:
            mask=done.view(-1,*([1]*(dst.ndim-1)))
            torch.where(mask,orig,dst,out=dst)

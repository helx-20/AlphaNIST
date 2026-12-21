"""Restore saved NIST frames with the same fields as the training-time split."""
import torch
from clone_state import Clone, get_reset_state, set_reset_state


class ForkState(Clone):
    def __init__(self, env):
        super().__init__(env.unwrapped)
        self.env = env
        self.lanes = torch.arange(env.num_envs, device=env.device)
        self.history = {f'{g}_{key}': b
                        for g,group in self.raw.observation_manager._group_obs_term_history_buffer.items()
                        for key,b in group.items()}
        self.variant = self.raw.event_manager.get_term_cfg('assembly_variants').func
        self.mesh = torch.tensor([self.variant.variant_names.index(t) for t in self.acc.variant_names],
                                 device=env.device)

    def state(self, ids):
        return get_reset_state(self.raw, ids, self.acc.reset_assets, True)

    def buffers(self):
        d = dict(age=self.raw.episode_length_buf, slot=self.acc.sampled_slots, cell=self.acc.sampled_cells,
                 action=self.raw.action_manager.action, prev=self.raw.action_manager.prev_action,
                 warm=self.warm, mu=self.mu, friction=self.friction)
        for name,b in self.history.items():
            d['hist_'+name] = b.buffer
            d['count_'+name] = b._num_pushes
        return d

    def snapshot(self, obs, action, score, top):
        frame = {key: x.clone() for key,x in self.buffers().items()}
        frame.update(state=self.state(self.lanes), sent=action.clone(), score=score, top=top)
        frame.update({'obs_'+k: v.clone() for k,v in obs.items()})
        return frame

    def reset_to(self, x):
        self.restore(torch.ones_like(self.lanes, dtype=torch.bool))
        acc = self.acc
        slots = x['slot']
        # Discard the previous assignment. No incomplete prefix contributes a result.
        acc.sampled_slots.fill_(-1)
        reset = acc._sampler.reset
        acc._sampler.reset = lambda **kw: reset(state_ids=slots, **kw)
        try:
            self.env.reset()
        finally:
            acc._sampler.reset = reset
        assert torch.equal(slots, acc.sampled_slots)
        assert torch.equal(x['cell'], acc.sampled_cells)
        self.mu.copy_(x['mu'])
        self.friction.copy_(x['friction'])
        set_reset_state(self.raw, x['state'], self.lanes, acc.reset_assets, True)
        self.raw.scene.write_data_to_sim()
        self.raw.sim.forward()
        for key,v in self.buffers().items():
            v.copy_(x[key])
        acc._sampler.state_ids.torch.copy_(slots)
        # Never push a new observation onto the restored five-frame history.
        obs = self.env.get_observations()
        for k,v in obs.items():
            v.copy_(x['obs_'+k])
        for key,v in self.buffers().items():
            assert torch.equal(v,x[key]), key
        assert torch.equal(self.variant.variant_ids.long(), self.mesh[x['cell'] % 5])
        assert torch.equal(self.variant.held_asset.mesh_variant_ids.torch.long(), self.variant.variant_ids.long())
        assert torch.equal(self.variant.fixed_asset.mesh_variant_ids.torch.long(), self.variant.variant_ids.long())
        error = (self.state(self.lanes) - x['state']).abs().amax(1)
        if not error.max().item() <= 1e-4:
            raise RuntimeError(f'Immediate physical state mismatch {float(error.max())}')
        return obs, error

    def insert(self, x, ids, obs, protect):
        """Replace only free lanes. Confirm other live states are unchanged."""
        acc = self.acc
        others = torch.where(protect)[0]
        assert not protect[ids].any() and len(ids.unique())==len(ids)
        before = self.state(others) if len(others) else None
        warm = self.warm[others]
        assert torch.equal(acc.state_cell_indices[x['slot']], x['cell'])
        self.mu[ids] = x['mu']
        self.friction[ids] = x['friction']
        set_reset_state(self.raw,x['state'],ids,acc.reset_assets,True)
        self.raw.scene.write_data_to_sim()
        self.raw.sim.forward()
        for key,v in self.buffers().items():
            v[ids] = x[key]
        acc._sampler.state_ids.torch[ids] = x['slot']
        for k,v in obs.items():
            v[ids] = x['obs_'+k]
        for key,v in self.buffers().items():
            assert torch.equal(v[ids],x[key]), key
        if len(others):
            assert torch.equal(warm,self.warm[others]) and torch.equal(before,self.state(others))
        for body in (self.variant.held_asset,self.variant.fixed_asset):
            assert torch.equal(body.mesh_variant_ids.torch[ids].long(),self.mesh[x['cell']%5])
        error = (self.state(ids)-x['state']).abs().amax(1)
        if not error.max().item() <= 1e-4:
            raise RuntimeError(f'Immediate physical state mismatch {float(error.max())}')
        return error

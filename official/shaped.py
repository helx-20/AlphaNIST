"""Single-task gear-v0r, s1. Leave the official scene and mesh indices intact."""
from types import SimpleNamespace
import torch

GEAR = 'gear_mesh_large'


def progress(distance, scales):
    return sum(1-torch.tanh(distance.clamp_min(0)/s) for s in scales)/len(scales)


def s1(reach, goal, success):
    """Reward rate before RewardManager multiplies by 0.04."""
    value = .15*progress(reach, (.25,.06,.015)) + .20*progress(goal, (.6,.15,.04,.01))
    value = torch.where(success, 2., value).nan_to_num(nan=0.).clamp(-20.,20.)
    return .0625*(value + success.float()*400.)


def gear_reward(env):
    import isaaclab.utils.math as mu
    from isaaclab_tasks.contrib.nist.assembly_keypoints import PANDA_HAND
    var = env.event_manager.get_term_cfg('assembly_variants').func
    robot = env.scene['robot']
    if not hasattr(env, '_gear_geometry'):
        offset = PANDA_HAND.gripper_center_grasp_point
        hand = robot.body_names.index('panda_hand')
        xyz = torch.tensor(offset.pos,device=env.device).expand(env.num_envs,-1)
        env._gear_geometry = hand, xyz, var.variant_names.index(GEAR)
    hand, xyz, idx = env._gear_geometry
    torch._assert_async((var.variant_ids == idx).all(), 'wrong gear mesh')
    torch._assert_async((var.held_asset.mesh_variant_ids.torch == idx).all(), 'wrong held mesh')
    p = robot.data.body_link_pos_w.torch[:,hand]
    q = robot.data.body_link_quat_w.torch[:,hand]
    center = p + mu.quat_apply(q, xyz)
    grip = var.apply('held_grasp_point',env.scene['held_asset'])[0]
    align = var.apply('held_align',env.scene['held_asset'])[0]
    goal = var.apply('assembled',env.scene['fixed_asset'])[0]
    # Reference uses relative frames. Rigid rotations preserve these distances.
    return s1((grip-center).norm(dim=1), (align-goal).norm(dim=1),
              env.termination_manager.get_term('success').bool())


def configure(cfg):
    from isaaclab_tasks.contrib.nist.utils.variant_event_combinators import variant_reset_accumulator
    class GearBank(variant_reset_accumulator):
        def _precollect(self, env, reset_term):
            # Only the accumulator sees a one-column label table. The reset
            # events themselves still use the real mesh ID and asset offsets.
            events = env.event_manager
            get = events.get_term_cfg
            key = self._variant_context_name
            var = get(key).func
            idx = var.variant_names.index(GEAR)
            local = SimpleNamespace(variant_names=(GEAR,), variant_ids=torch.zeros_like(var.variant_ids),
                                    prepare=lambda x: var.prepare(torch.full_like(x,idx)))
            self._variant_context_name = '_gear_bank'
            events.get_term_cfg = lambda name: SimpleNamespace(func=local) if name=='_gear_bank' else get(name)
            try:
                super()._precollect(env,reset_term)
            finally:
                events.get_term_cfg = get
                self._variant_context_name = key
            assert len(self.state_tag_names)==7 and self.variant_names==(GEAR,)
            assert torch.isfinite(self.state_data).all()
            print('GEAR_BANK', idx, torch.bincount(self.state_cell_indices).tolist(), flush=True)
    assert abs(cfg.sim.dt*cfg.decimation-.04)<1e-8
    assert cfg.rewards.success_reward.weight==25.
    cfg.events.reset_strategies.func = GearBank
    cfg.rewards.success_reward.func = gear_reward
    cfg.rewards.success_reward.weight = 1.

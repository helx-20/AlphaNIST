"""One policy. Local task columns are distinct from the physical mesh IDs."""
from types import SimpleNamespace
from run_event import event
import torch
from shaped import s1
from five_terms import peg16, peg12, rod8, rj45

TASKS = ('gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45')


def rates(f, local, fail):
    success = f['succ']
    gear = s1(f['obj_in_ee'].norm(dim=1),f['rel_pos'].norm(dim=1),success)
    values = [gear]
    for module in (peg16,peg12,rod8,rj45):
        if sum(module.W.values()) > .800000001:
            raise ValueError('excess shaping')
        terms = module.parts(f, {})
        shaped = sum(w*terms[k] for k,w in module.W.items())
        value = torch.where(success,2.,shaped).nan_to_num(nan=0.).clamp(-20.,20.)
        if module is rj45:
            values.append(.04*(value+623.*success))
        else:
            # RewardManager multiplies the entire rate by 40 ms.
            values.append(.125*(value+200.*success)-12.5*fail)
    return torch.stack(values,1).gather(1,local[:,None]).squeeze(1)


def five_reward(env):
    import isaaclab.utils.math as mu
    from isaaclab_tasks.contrib.nist.assembly_keypoints import PANDA_HAND
    var = env.event_manager.get_term_cfg('assembly_variants').func
    robot = env.scene['robot']
    if not hasattr(env,'_five_geometry'):
        offset = PANDA_HAND.gripper_center_grasp_point
        hand = robot.body_names.index('panda_hand')
        fingers = [i for i,k in enumerate(robot.joint_names) if k.startswith('panda_finger_joint')]
        assert len(fingers)==2
        tensor = lambda x: torch.tensor(x,device=env.device).expand(env.num_envs,-1)
        mesh = torch.tensor([var.variant_names.index(k) for k in TASKS],device=env.device)
        env._five_geometry = hand,fingers,tensor(offset.pos),tensor(offset.quat),mesh
        env._five_metrics = torch.zeros((5,5),device=env.device,dtype=torch.float64)
    hand,fingers,xyz,quat,mesh = env._five_geometry
    cells = env.event_manager.get_term_cfg('reset_strategies').func.sampled_cells
    local = cells.long()%5
    ids = mesh[local]
    torch._assert_async(((cells>=0)&(var.variant_ids==ids)&
                         (var.held_asset.mesh_variant_ids.torch==ids)).all(),'reset and meshes disagree')
    ee = mu.combine_frame_transforms(robot.data.body_link_pos_w.torch[:,hand],
                                     robot.data.body_link_quat_w.torch[:,hand],xyz,quat)
    obj = env.scene['held_asset']
    grip = var.apply('held_grasp_point',obj)
    align = var.apply('held_align',obj)
    goal = var.apply('assembled',env.scene['fixed_asset'])
    rp,rq = mu.subtract_frame_transforms(*goal,*align)
    op,oq = mu.subtract_frame_transforms(*ee,*grip)
    x,y,_ = mu.euler_xyz_from_quat(rq)
    org = env.scene.env_origins
    org = getattr(org,'torch',org)
    term = env.termination_manager.get_term
    success = term('success').bool()
    fail = term('abnormal') | term('assembly_contact_force') | term('oob')
    f = dict(succ=success,act=env.action_manager.action,rel_pos=rp,rel_quat=rq,
             obj_in_ee=op,obj_in_ee_quat=oq,ee_quat=ee[1],ee_pos=ee[0]-org,
             obj_pos=obj.data.root_pos_w.torch-org,align_pos=align[0]-org,
             grasp_pos=grip[0]-org,rel_tilt=mu.wrap_to_pi(x).abs()+mu.wrap_to_pi(y).abs(),
             grip_q=robot.data.joint_pos.torch[:,fingers].mean(1))
    rate = rates(f,local,fail)
    # Window diagnostics only. Solver faults invalidate the provisional run.
    stats = torch.stack([torch.ones_like(rate),success|fail|term('time_out'),
                         success & ~fail,fail,.04*rate],1)
    env._five_metrics.add_((local[:,None]==torch.arange(5,device=env.device)).float().T @ stats)
    return rate


def configure(cfg, *, official=False, failure_only=False):
    from isaaclab_tasks.contrib.nist.utils.variant_event_combinators import variant_reset_accumulator
    class FiveBank(variant_reset_accumulator):
        def _precollect(self,env,reset_term):
            events = env.event_manager
            get = events.get_term_cfg
            key = self._variant_context_name
            var = get(key).func
            mesh = torch.tensor([var.variant_names.index(k) for k in TASKS],device=env.device)
            local_ids = torch.zeros_like(var.variant_ids)
            def prepare(x):
                local_ids.copy_(x)
                var.prepare(mesh[x.long()])
            local = SimpleNamespace(variant_names=TASKS,variant_ids=local_ids,prepare=prepare)
            self._variant_context_name = '_five_bank'
            events.get_term_cfg = lambda name: SimpleNamespace(func=local) if name=='_five_bank' else get(name)
            try:
                super()._precollect(env,reset_term)
            finally:
                events.get_term_cfg = get
                self._variant_context_name = key
            counts = torch.bincount(self.state_cell_indices)
            assert len(counts)==35 and counts.min()>0 and torch.isfinite(self.state_data).all()
            print('FIVE_BANK',TASKS,mesh.tolist(),counts.view(7,5).tolist(),flush=True)
    assert abs(cfg.sim.dt*cfg.decimation-.04)<1e-8 and cfg.rewards.success_reward.weight==25.
    cfg.events.reset_strategies.func = FiveBank
    if failure_only:
        assert not official
        from failure_only import configure as configure_failure
        configure_failure(cfg)
        return
    if official:
        assert cfg.rewards.success_reward.func.__name__ == 'success_reward'
        event('FIVE_OFFICIAL', cfg.rewards.success_reward, flush=True)
        return
    cfg.rewards.success_reward.func = five_reward
    cfg.rewards.success_reward.weight = 1.

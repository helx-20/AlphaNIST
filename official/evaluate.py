"""Official random-start diagnostic or paper-style frozen mixed bank. No policy updates."""
import hashlib
import json
import os
from pathlib import Path

import warp as wp
wp.config.enable_backward = False
import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.entrypoints import run_train_cli
from guard import execute, limits

model = Path(os.environ['MODEL'])
assert model.suffix == '.pt'
output = Path(os.environ['RESULT'])
factor = float(os.environ['NIST_CAP'])
assert factor in (0.,.9)
seed = int(os.environ.get('EVAL_SEED','7341'))
n = int(os.environ.get('LANES','512'))
mixed = os.environ.get('MIXED_BANK')
gear = os.environ.get('NIST_REWARD') == 'gear-v0r'
five = os.environ.get('NIST_REWARD') == 'five'
five_seconds = int(os.getenv('FIVE_SECONDS','14'))
if five:
    if five_seconds not in (14,15):
        raise ValueError('Five-task evaluation accepts 14 or 15 seconds')
    from five import TASKS
if (gear or five) and not mixed:
    raise ValueError('Specify a distinct frozen mixed bank for this task set')
capture_dir = os.getenv('CAPTURE_DIR')
if capture_dir:
    from capture import Capture
    root = Path('/mnt/mnt1/linxuan/AlphaNIST/official/rollouts').resolve()
    folder = Path(capture_dir).resolve()
    if not (five and mixed and seed >= 100000 and os.path.ismount('/mnt/mnt1')
            and folder.is_relative_to(root) and folder != root
            and Path(mixed).resolve() == folder/'bank.pt'
            and output.resolve() == folder/'index.json'):
        raise ValueError('Capture requires a separate fresh bank and seed range on bulk storage')
make = gym.make

def random_start(task, **kwargs):
    if task == 'IsaacContrib-NIST-Franka':
        cfg = kwargs['cfg']
        if mixed:
            if five:
                from five import configure
                configure(cfg)
                cfg.episode_length_s = float(five_seconds)
            elif gear:
                from shaped import configure
                configure(cfg)
            else:
                cfg.episode_length_s = 15.
        else:
            cfg.play_mode()
        cfg.scene.num_envs = n
        cfg.events.reset_strategies.params['monitor_exclude_terms'] = ['solver_fault']
    return make(task, **kwargs)

@torch.inference_mode()
def evaluate(self, **kwargs):
    env = self.env
    raw = env.unwrapped
    actor = self.alg.actor
    actor.load_state_dict(torch.load(model, map_location=env.device, weights_only=False)['actor_state_dict'])
    actor.eval()
    cap = limits(env.device, factor) if factor else None
    variant = raw.event_manager.get_term_cfg('assembly_variants').func
    if not mixed:
        result = trial(env, actor, cap, variant, seed)
    else:
        if five:
            assert int(env.max_episode_length)==25*five_seconds and n in (640,1280,2560)
        elif gear:
            assert int(env.max_episode_length)==350 and n in (512,1024,2048,4096)
        else:
            assert n == 640 and int(env.max_episode_length) == 375
        acc = raw.event_manager.get_term_cfg('reset_strategies').func
        bank = Path(mixed)
        info = dict(tasks=list(acc.variant_names), tags=list(acc.state_tag_names), assets=acc.reset_assets)
        if capture_dir:
            from capture import check_disjoint
            reference = Path('/mnt/mnt1/linxuan/AlphaNIST/official/eval7341/five7341.pt')
            if hashlib.sha256(reference.read_bytes()).hexdigest() != '7670e6803ee4b98f4b7dd194721669dc60af10136fa5a3920e7182c18e309bf8':
                raise ValueError('Unexpected reference bank')
            check_disjoint(dict(info=info,state=acc.state_data,cells=acc.state_cell_indices),
                           torch.load(reference,weights_only=True,map_location='cpu'))
            folder.mkdir(parents=True,exist_ok=False)
        if not bank.exists():
            state = acc.state_data.cpu()
            cells = acc.state_cell_indices.cpu()
            assert torch.isfinite(state).all() and (cells>=0).all()
            with bank.open('xb') as stream:
                torch.save(dict(info=info,state=state,cells=cells),stream)
        frozen = torch.load(bank, weights_only=True, map_location=env.device)
        assert frozen['info']==info
        assert torch.isfinite(frozen['state']).all()
        assert frozen['cells'].shape==acc.state_cell_indices.shape
        counts = torch.bincount(frozen['cells'].long())
        nt = 5 if five else (1 if gear else 20)
        assert len(counts)==len(info['tags'])*nt and counts.min()>0
        expected = os.getenv('BANK_SHA256')
        if expected and expected != hashlib.sha256(bank.read_bytes()).hexdigest():
            raise ValueError('Unexpected evaluation bank')
        acc.state_data.copy_(frozen['state'])
        acc.state_cell_indices.copy_(frozen['cells'])
        assert len(info['tasks'])==nt and len(info['tags'])>1
        if five:
            assert info['tasks']==list(TASKS) and len(info['tags'])==7
            physical = [variant.variant_names.index(k) for k in TASKS]
        if gear:
            assert info['tasks']==['gear_mesh_large'] and len(info['tags'])==7
        result = dict(bank=hashlib.sha256(bank.read_bytes()).hexdigest(),info=info,trials=[])
        if five:
            result['horizon_steps'] = int(env.max_episode_length)
        reset = acc._sampler.reset
        batches = 5*32768//n if five else (32768//n if gear else 5)
        if os.getenv("FIVE_QUICK") == "1":
            if not five or capture_dir or n != 2560:
                raise ValueError('Quick validation requires five tasks, 2560 lanes, no capture')
            batches = 8
            result['quick_per_task'] = 4096
        if capture_dir:
            batches = int(os.environ.get('CAPTURE_BATCHES','1'))
            if not 1 <= batches <= 64:
                raise ValueError('Expected 1 to 64 batches')
        risk_prefix=os.getenv('RESET_TRIAL')
        if risk_prefix:
            from reset_trial import MODES, prepare, draw_reset
            if not (five and factor==.9 and n==2560 and seed>=200000 and not capture_dir
                    and os.getenv("FIVE_QUICK")!="1" and five_seconds==15):
                raise ValueError('Require separate 15-second five-task reset diagnostic')
            result['proposal'],weights=prepare(env,acc,frozen,model,risk_prefix,n)
            result['proposal']['q']={name:q.tolist() for name,q in weights.items()}
            batches=8*len(MODES)
        repeat_source=os.getenv('REPEAT_SOURCE')
        if repeat_source:
            from repeat_panel import panel
            assert five and n==1280 and factor==.9 and five_seconds==15 and seed>=300000
            assert not (risk_prefix or capture_dir or os.getenv("FIVE_QUICK"))
            result['panel']=panel(repeat_source,result['bank'],hashlib.sha256(model.read_bytes()).hexdigest())
            fixed_slots=torch.tensor([x[3] for x in result['panel']],device=env.device)
            assert frozen['cells'][fixed_slots].tolist()==[5*x[4]+x[0] for x in result['panel']]
            batches=30
        for k in range(batches):
            trial_seed = seed + k
            if repeat_source:
                slots=fixed_slots
            elif risk_prefix:
                trial_seed=seed+k//len(MODES)
                mode=MODES[k%len(MODES)]
                slots=draw_reset(frozen['cells'].cpu(),weights[mode],trial_seed,n//5).to(env.device)
            elif gear:
                g = torch.Generator().manual_seed(trial_seed)
                slots = torch.randint(len(frozen['cells']),(n,),generator=g).to(env.device)
            else:
                slots = draw(acc.state_cell_indices.cpu(),trial_seed,nt,n//nt).to(env.device)
            def force(*args, **kw):
                return reset(*args,state_ids=slots,**kw)
            acc._sampler.reset = force
            try:
                env.reset()
            finally:
                acc._sampler.reset = reset
            assert torch.equal(acc.sampled_slots,slots)
            if five:
                desired = torch.tensor(physical,device=env.device).repeat_interleave(n//5)
                assert torch.equal(variant.variant_ids.long(),desired)
                assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
            elif gear:
                assert (variant.variant_ids==variant.variant_names.index('gear_mesh_large')).all()
            else:
                assert torch.equal(variant.variant_ids.long(),torch.arange(20,device=env.device).repeat_interleave(32))
            # Match variant_progress_context._update without mutating termination state.
            import isaaclab.utils.math as math_utils
            held = variant.apply("held_align", raw.scene["held_asset"])
            fixed = variant.apply("assembled", raw.scene["fixed_asset"])
            pos, quat = math_utils.subtract_frame_transforms(*fixed, *held)
            rx, ry, _ = math_utils.euler_xyz_from_quat(quat)
            tilt = math_utils.wrap_to_pi(rx).abs() + math_utils.wrap_to_pi(ry).abs()
            start = torch.stack([pos[:,:2].norm(dim=1),pos[:,2],tilt],dim=1)
            assert torch.isfinite(start).all()
            recorder = Capture(raw) if capture_dir else None
            row = trial(env, actor, cap, variant, trial_seed, recorder)
            row['start_xy_z_tilt'] = start[row['lane']].tolist()
            row['tag'] = (frozen['cells'][slots[row['lane']]]//nt).tolist()
            row['slots'] = slots[row['lane']].tolist()
            if risk_prefix:
                row['mode']=mode
                row['attempted_slots']=slots.tolist()
                row['iw']=(weights['uniform']/weights[mode])[slots.cpu()[row['lane']]].tolist()
            if recorder is not None:
                recorder.save(capture_dir,result['bank'],row)
                del recorder
            result['trials'].append(row)
    with output.open('x') as f:
        json.dump(result,f,allow_nan=False)


def draw(cells,seed,nt,per_task):
    g = torch.Generator().manual_seed(seed)
    picks = []
    for task in range(nt):
        pool = torch.where(cells % nt == task)[0]
        picks.append(pool[torch.randint(len(pool),(per_task,),generator=g)])
    return torch.cat(picks)


def trial(env,actor,cap,variant,seed,recorder=None):
    raw = env.unwrapped
    initial = variant.variant_ids.clone()
    observer=None
    if os.getenv('NIST_ACTION_TAIL')=='1':
        from action_tail import ActionTail
        assert os.getenv('FIVE_QUICK')=='1' and cap is not None and factor==.9 and recorder is None
        observer=ActionTail.from_start(cap,n)
    probe = None
    if os.getenv('NIST_VALUE_AUDIT')=='1':
        from value_probe import ValueProbe
        assert five and mixed and n==2560 and five_seconds==15 and factor==.9 and recorder is None
        assert os.getenv('FIVE_QUICK')=='1' and 8741<=seed<8749
        probe = ValueProbe()
    obs = env.get_observations()
    digest = hashlib.sha256()
    for key in sorted(obs.keys()):
        digest.update(obs[key].cpu().contiguous().numpy().tobytes())
    flags = ['solver_fault','abnormal','assembly_contact_force','oob','success','time_out']
    result = torch.zeros((n,len(flags)),dtype=torch.bool,device=env.device)
    length = torch.zeros(n,dtype=torch.long,device=env.device)
    thresholds = torch.stack([limits(env.device, f) for f in (.9, 1.)])
    exceed = torch.zeros((n,2), dtype=torch.long, device=env.device)
    torch.manual_seed(seed+50000)
    pause=os.getenv('NIST_EVAL_COOL')=='1'
    if pause:
        from device_cooling import evaluation_pause
        margin=os.getenv('NIST_EVAL_MARGIN')=='1'
        if margin:
            print('EVAL_MARGIN',seed,flush=True)
    for t in range(int(env.max_episode_length)):
        if pause:
            evaluation_pause(t,margin)
        if recorder is not None:
            recorder.record(obs)
        if probe is not None:
            probe.record(t,obs,length)
        a = actor(obs, stochastic_output=True)
        if observer is not None:
            observer.add(a,actor,length==0)
        # Compare raw arm commands before clipping, only through the first terminal action.
        exceed.add_((a[:,None,:7].abs() > thresholds).any(-1) & (length[:,None] == 0))
        obs,_,done,_ = env.step(execute(a,cap))
        closed = (length==0) & done.bool()
        values = torch.stack([raw.termination_manager.get_term(k) for k in flags],1)
        result |= values & closed[:,None]
        length.masked_fill_(closed,t+1)
    assert (length>0).all() and result.any(1).all()
    keep = ~result[:,0]
    d = dict(seed=seed, model=model.name, sha=hashlib.sha256(model.read_bytes()).hexdigest(),
             factor=factor,initial=digest.hexdigest(), names=list(variant.variant_names),
             excluded=int((~keep).sum()),flags=flags[1:],lane=keep.nonzero().flatten().tolist(),
             task=initial[keep].tolist(), length=length[keep].tolist(),outcome=result[keep,1:].int().tolist())
    if os.getenv('RESET_TRIAL'):
        # Charge terminated solver-fault lanes without retaining their outcomes.
        d['charged_steps']=length.reshape(5,-1).sum(1).tolist()
    d['raw_over_09_10'] = exceed[keep].sum(0).tolist()
    if observer is not None:
        d['action_tail']=observer.finish(keep,length,d['raw_over_09_10'][0])
    if probe is not None:
        d['critic_by_age'] = probe.finish(model,keep.nonzero().flatten(),length)
    print('EVAL_DONE', int(keep.sum()),result[keep].sum(0).tolist(),flush=True)
    return d


gym.make = random_start
OnPolicyRunner.learn = evaluate
raise SystemExit(run_train_cli(['--rl_library','rsl_rl','--task','IsaacContrib-NIST-Franka',
                                '--num_envs',str(n),'--seed',str(seed),'--max_iterations','1']))

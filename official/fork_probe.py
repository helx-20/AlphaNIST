"""Counterfactual forks from just before a failure. Frozen actor, no PPO updates."""
import json
import os
from device_cooling import cool, temperature
from pathlib import Path
import warp as wp
wp.config.enable_backward = False
import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.entrypoints import run_train_cli
from fork_panel import Panel, FLAGS, outcomes, validate
from fork_state import ForkState
from guard import limits, execute
from five import TASKS, configure
from state_risk import Risk, digest, load, check_disjoint
from split_plan import plan


root = Path('/mnt/mnt1/linxuan/AlphaNIST/official')
folder = Path(os.environ['FORK_DIR'])
model = Path(os.environ['MODEL'])
prefix = root/'rollouts/StableScale20'
seed = int(os.environ['FORK_SEED'])
n = int(os.environ.get('LANES', '2560'))
warmup = int(os.environ.get('WARMUP', '700'))
span = int(os.environ.get('FORK_TICKS', '640'))
factor = float(os.environ.get('NIST_CAP', '0'))
horizon = 375 if factor else 350
fresh = 30
copies = 32
assert factor in (0.,.9) and n % copies == 0 and seed >= 500000
assert warmup >= 20 and span > 0 and model.name == 'model_53000.pt'
assert os.path.ismount('/mnt/mnt1') and folder.resolve().is_relative_to(root/'balanced20')
folder.mkdir(mode=0o700, exist_ok=True)
make = gym.make


def build(task, **kwargs):
    if task == 'IsaacContrib-NIST-Franka':
        cfg = kwargs['cfg']
        configure(cfg, official=True)
        cfg.episode_length_s = horizon / 25
        cfg.events.reset_strategies.params['monitor_exclude_terms'] = ['solver_fault']
    return make(task, **kwargs)


def step(env, sent):
    obs, _, done, info = env.step(sent)
    term = env.unwrapped.termination_manager
    flags = torch.stack([term.get_term(k) for k in FLAGS], 1)
    if 'Info/NonfiniteRecovery' in info.get('log', {}):
        raise RuntimeError('Nonfinite recovery during probe')
    torch._assert_async((done.bool() == flags.any(1)).all(), 'terminal flags mismatch')
    return obs, done.bool(), flags


def collect(clone, actor, net, cap):
    env = clone.env
    raw = clone.raw
    gen = torch.Generator(device=env.device).manual_seed(seed+20000)
    panel = Panel(env.device, seed+30000)
    torch.manual_seed(seed+50000)
    obs = env.get_observations()
    assert not raw.episode_length_buf.any()
    counts = torch.zeros(5,4,dtype=torch.long,device=env.device)
    ones = torch.ones(n,device=env.device)
    for tick in range(1,warmup+span+1):
        sent = execute(actor(obs, stochastic_output=True), cap)
        if tick > warmup-20:
            cloud = obs['perception'].reshape(n,768,3)[:,::16].flatten(1)
            scores = net(torch.cat((obs['policy'],cloud),1)).softmax(1)[:,1]
            task = clone.acc.sampled_cells.long()%5
            src,_,_ = plan(task,raw.episode_length_buf,ones,scores,gen)
            top = torch.zeros_like(ones,dtype=torch.bool)
            top[src] = True
            panel.push(clone.snapshot(obs,sent,scores,top))
        obs, done, flags = step(env,sent)
        if tick > warmup:
            fault, fail = outcomes(flags)
            fail &= done
            counts.index_add_(0, task, torch.stack((ones.bool(), done & ~fault, fail, fault),1).long())
            panel.collect(tick,torch.where(fail)[0],flags)
        if tick%64 == 0 or tick == warmup+span:
            print('STREAM',tick,counts.sum(0).tolist(),cool(),flush=True)
    rows, states = panel.finish()
    assert len(rows['id']) == int(counts[:,2].sum())
    return dict(rows=rows,states=states,counts=counts.cpu())


def save(path, data):
    with path.open('xb') as f:
        torch.save(data,f)


def replay(clone, actor, cap, states, indices, batch_id):
    env = clone.env
    # Use 32 destinations per state. First 30 get independent policy draws.
    # The last two replay the original commands for exactly k steps on source rows.
    m = len(indices)
    ids = torch.cat((indices, indices.new_zeros(n//copies-m)))
    g = torch.Generator().manual_seed(seed+70000+batch_id)
    lanes = torch.randperm(n,generator=g).view(-1,copies)
    reverse = lanes.flatten().argsort()
    source = ids.repeat_interleave(copies)[reverse]
    take = lanes[:m].to(env.device)
    x = {name:v[source].to(env.device) for name,v in states.items()}
    obs, err = clone.reset_to(x)
    random_seed = seed+90000+batch_id
    torch.manual_seed(random_seed)
    force = (reverse.to(env.device)%copies >= fresh) & ~x['control']
    valid = reverse.to(env.device) < m*copies
    first = torch.zeros(n,dtype=torch.long,device=env.device)
    flags = torch.zeros(n,len(FLAGS),dtype=torch.bool,device=env.device)
    discrepancy = torch.full((n,20),-1.,device=env.device)
    duration = int((horizon-x['age'][valid]).max())
    check = torch.where(force & valid)[0]
    spread = None
    for j in range(duration):
        a = execute(actor(obs,stochastic_output=True), cap)
        if j == 0:
            spread = (a[take[:,:fresh]].std(1)**2).sum(1)
            assert (spread>0).all()
        if j < 20:
            active = force & (x['lead'] > j) & (first == 0)
            if len(check):
                error = (clone.state(check) - x['path'][check,j]).abs().amax(1)
                discrepancy[check,j] = torch.where(active[check],error,-1.)
            a = torch.where(active[:,None],x['tape'][:,j],a)
        obs, done, y = step(env,a)
        closed = (first==0) & done
        flags |= closed[:,None] & y
        first.masked_fill_(closed,j+1)
        if (j+1)%100 == 0:
            cool()
        if (j+1)%10 == 0 and (first[valid]>0).all():
            break
    assert (first[valid]>0).all() and ((first+x['age'])[valid]<=horizon).all()
    assert flags[valid].any(1).all()
    return dict(indices=indices, seed=random_seed, lanes=lanes[:m], length=first[take].cpu(),
                flags=flags[take].cpu(), path_error=discrepancy[take[:,fresh:]].cpu(),
                initial_error=err[take].cpu(), spread=spread.cpu())


@torch.inference_mode()
def probe(self, **kwargs):
    from isaaclab_tasks.contrib.nist.utils.variant_sampling import BalancedVariantScore
    env = self.env
    assert env.num_envs == n and env.clip_actions is None and int(env.max_episode_length) == horizon
    actor = self.alg.actor.eval()
    assert not actor.is_recurrent and not self.is_distributed
    actor.load_state_dict(torch.load(model,map_location=env.device,weights_only=False)['actor_state_dict'])
    cap = limits(env.device,factor) if factor else None
    classifier = load(prefix.with_suffix('.pt'))
    cfg = dict(n=n, seed=seed, warmup=warmup, ticks=span, sha=digest(model), factor=factor,
               horizon=horizon, fresh=fresh, copies=copies, tasks=list(TASKS), flags=list(FLAGS),
               classifier=digest(prefix.with_suffix('.pt')))
    assert cfg['sha'] == classifier['summary']['sha']
    assert cfg['classifier'] == '230fee1ad8efe25aafde77d7bcb50c07a7315bf86fe306480ab128cb5082b2f6'
    net = Risk().to(env.device).eval()
    net.load_state_dict(classifier['model'])
    clone = ForkState(env)
    acc = clone.acc
    score, = acc._sampler._scores
    assert type(score) is BalancedVariantScore and score.cfg.num_variants == 5 and score.cfg.num_labels == 7
    assert acc._sampler.cfg.uniform_weight == 0 and list(acc.variant_names)==list(TASKS)
    info = dict(tasks=list(acc.variant_names), tags=list(acc.state_tag_names), assets=acc.reset_assets)
    harvest = os.getenv('FORK_MATCH_REFERENCE')
    calibration = os.getenv('FORK_TARGET_REFERENCE')
    ranking = os.getenv('FORK_RANK_REFERENCE')
    reference = os.getenv('FORK_UNIFORM_REFERENCE') or harvest or calibration or ranking
    if ranking:
        assert not os.getenv('FORK_UNIFORM_REFERENCE') and not harvest and not calibration
        assert folder.name in ('rank53','branchGate53') and factor==0.
    if calibration:
        assert not os.getenv('FORK_UNIFORM_REFERENCE') and not harvest
        assert folder.name in ('calibration53','calibrationRepeat53',
                               'comboCalibration53','comboRepeat53','isolate53','freshJoint53')
        if folder.name=='calibrationRepeat53':
            assert os.getenv('FORK_TARGET_BASE')=='1' and not os.getenv('NIST_BRANCH_CAUSE')
    if harvest:
        assert not os.getenv('FORK_UNIFORM_REFERENCE') and folder.name=='harvest53'
    if reference:
        ref = Path(reference).resolve(strict=True)
        assert ref.is_relative_to(root/'balanced20') and ref.parent!=folder.resolve()
        assert warmup>=horizon and os.getenv('FORK_ROLLING')=='1'
        previous=load(ref)
        match=dict(cfg,factor=0.,horizon=350) if calibration else cfg
        assert previous['cfg']==match
        cfg.update(source_sampler='uniform_within_task', reference_panel=digest(ref))
        from gear_check import groups
        cfg['sensitivity_slots']=[r['slot'] for r in groups(previous,n,seed+100000)[2]]
        assert previous['bank']['info']==info
        acc.state_data.copy_(previous['bank']['state'])
        acc.state_cell_indices.copy_(previous['bank']['cells'])
        x=previous['states']
        cfg['matching_material_rows']=int(((clone.mu.cpu()[x['lane']]==x['mu']).all(1)
            & (clone.friction.cpu()[x['lane']]==x['friction']).flatten(1).all(1)).sum())
        cfg['reference_rows']=len(x['lane'])
        del previous,x
    if ranking:
        from cause_risk import network
        from rolling_rank import run as rank_stream
        nets=dict(binary=net)
        digests=dict(binary=cfg['classifier'])
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for key,file in [('safety','StableCause20.pt'),('equal','StableEqual20.pt')]:
                source=prefix.with_name(file)
                assert ('sampling' in load(source)['summary'])==(key=='equal')
                nets[key]=network(source,classifier['summary'],env.device)
                digests[key]=digest(source)
        if folder.name=='branchGate53':
            from branch_gate import run as gate
            del nets['binary'],digests['binary']
            return gate(clone,actor,nets,step,cool,folder,cfg,digests)
        return rank_stream(clone,actor,nets,step,cool,folder,cfg,digests)
    if calibration:
        if folder.name in ('comboCalibration53','comboRepeat53','isolate53','freshJoint53'):
            if folder.name=='freshJoint53':
                from fresh_joint import run as combined
            elif folder.name=='isolate53':
                from isolate_timeout import run as combined
            else:
                from combo_calibration import run as combined
            from cause_risk import network
            assert not os.getenv('FORK_TARGET_BASE') and not os.getenv('NIST_BRANCH_CAUSE')
            path=prefix.with_name('StableEqual20.pt')
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                equal=network(path,classifier['summary'],env.device)
            return combined(clone,actor,equal,step,cool,folder,cfg,cap,digest(path))
        from target_calibration import run as calibrate
        if os.getenv('FORK_TARGET_BASE')=='1':
            return calibrate(clone,actor,net,step,cool,folder,cfg,cap)
        from cause_risk import network
        path=Path(os.environ['NIST_BRANCH_CAUSE']).resolve(strict=True)
        assert path==prefix.with_name('StableCause20.pt').resolve(strict=True)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            branch=network(path,classifier['summary'],env.device)
        print('CALIBRATE_SAFETY',digest(path),flush=True)
        return calibrate(clone,actor,net,step,cool,folder,cfg,cap,branch,digest(path))
    if harvest:
        from frozen_harvest import compare
        cfg.update(source_sampler='upstream_matched')
        return compare(clone,actor,net,step,cool,folder,digest(ref),cfg)
    path = folder/'panel.pt'
    if not path.exists():
        bank = dict(info=info, state=acc.state_data.cpu(), cells=acc.state_cell_indices.cpu())
        refs = [root/'eval7341/five7341.pt',root/'validation8741/bank.pt']
        refs += [prefix.with_name(prefix.name+'-'+k)/'bank.pt' for k in ('train','valid','diag')]
        refs += [prefix.with_name(name)/'bank.pt' for name in classifier['summary']['extra_train']]
        assert [digest(p) for p in refs[2:]] == classifier['summary']['banks']
        for p in refs:
            check_disjoint(bank,load(p))
        print('SOURCE',cfg,len(refs),flush=True)
        if reference:
            from uniform_fork import UniformStarts
            draw=UniformStarts(acc.state_cell_indices,n,seed+40000)
            original=draw.attach(acc)
            try:
                acc.sampled_slots.fill_(-1)
                env.reset()
                panel=collect(clone,actor,net,cap)
                panel['draw_counts']=draw.counts.cpu()
            finally:
                acc._sampler.reset=original
        else:
            panel = collect(clone,actor,net,cap)
        save(path,dict(**panel,cfg=cfg,bank=bank))
        del panel
    panel = load(path)
    assert panel['cfg']==cfg and panel['bank']['info']==info
    acc.state_data.copy_(panel['bank']['state'])
    acc.state_cell_indices.copy_(panel['bank']['cells'])
    states = panel['states']
    validate(panel['rows'],states)
    sha = digest(path)
    if os.getenv('FORK_ROLLING')=='1':
        from fork_replay import same_lane, rolling
        assert not any(folder.glob('fork-*.pt'))
        gpu = {k:v.to(env.device) for k,v in states.items()}
        print('PANEL',len(panel['rows']['id']),len(states['id']),sha,flush=True)
        for name,func,seed_offset in [('original',same_lane,80000),('rolling',rolling,90000)]:
            dest = folder/(name+'.pt')
            if dest.exists():
                prior = load(dest)
                assert prior['panel']==sha
                continue
            cool()
            extra = dict(horizon=horizon) if name=='rolling' else {}
            data = func(clone,actor,cap,gpu,step,cool,seed+seed_offset,**extra)
            save(dest,dict(**data,panel=sha))
            print('FINISH',name,len(data['length']),float(data['initial_error'].max()),temperature(),flush=True)
        clone.restore(torch.ones_like(clone.lanes,dtype=torch.bool))
        assert torch.equal(clone.orig_mu,clone.mu) and torch.equal(clone.orig_friction,clone.friction)
        if reference and os.getenv('FORK_GEAR_CHECK')=='1':
            from gear_check import check
            dest=folder/'gear.json'
            if not dest.exists():
                result=check(clone,actor,load(ref),step,seed+100000)
                result['reference_panel']=cfg['reference_panel']
                with dest.open('x') as stream:
                    json.dump(result,stream,allow_nan=False,indent=2)
            print('GEAR_CHECK',dest,flush=True)
        print('FORK_COMPLETE',len(states['id']),flush=True)
        return
    order = states['age'].argsort(descending=True,stable=True)
    blocks = order.split(n//copies)
    print('PANEL', len(panel['rows']['id']), len(order), len(blocks), sha, flush=True)
    for i,indices in enumerate(blocks):
        dest = folder/f'fork-{i:03d}.pt'
        if dest.exists():
            batch = load(dest)
            assert batch['panel']==sha and torch.equal(batch['indices'],indices)
        else:
            cool()
            batch = replay(clone,actor,cap,states,indices,i)
            save(dest,dict(**batch,panel=sha))
        fault, fail = outcomes(batch['flags'])
        print('FORK',i+1,len(blocks),len(indices),int(fault.sum()),int(fail[:,:fresh].sum()),
              float(batch['initial_error'].max()),temperature(),flush=True)
    clone.restore(torch.ones_like(clone.lanes,dtype=torch.bool))
    assert torch.equal(clone.orig_mu,clone.mu) and torch.equal(clone.orig_friction,clone.friction)
    print('FORK_COMPLETE',len(blocks),flush=True)


gym.make = build
OnPolicyRunner.learn = probe
raise SystemExit(run_train_cli(['--rl_library','rsl_rl','--task','IsaacContrib-NIST-Franka',
                                '--num_envs',str(n),'--seed',str(seed),'--max_iterations','1']))

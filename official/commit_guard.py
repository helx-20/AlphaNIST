"""Guard training and publish checkpoints only after every contributing episode closes."""
import os
from run_event import event
from pathlib import Path
import torch
import torch.distributed as dist
from guard import limits, execute
from search_trial import SCORED,ONLINE,BLENDS


@torch.inference_mode()
def flush_window(metrics, ticks, multi, primary):
    # Rollout-created tensors must be mutated under inference mode.
    values = metrics.clone()
    if multi:
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    if primary:
        print("FIVE_WINDOW", ticks, values.tolist(), flush=True)
    metrics.zero_()
    return values


@torch.inference_mode()
def split_totals(branches, device, multi):
    # Slot IDs and clone state stay local to each simulator.
    counts = torch.zeros(dist.get_world_size() if multi else 1, device=device, dtype=torch.long)
    counts[dist.get_rank() if multi else 0] = branches
    if multi:
        dist.all_reduce(counts)
    return counts.tolist()


def install(runner, factor):
    env, alg = runner.env, runner.alg
    raw = env.unwrapped
    step, save, update = env.step, runner.save, alg.update
    multi = runner.is_distributed
    if multi and not dist.is_initialized():
        raise RuntimeError('Missing process group')
    primary = not multi or dist.get_rank() == 0
    if env.clip_actions is not None:
        raise RuntimeError('Unexpected additional clipping')
    if warm_sha := os.getenv('NIST_WARM_CHECK'):
        from warm_policy import install as install_warm
        install_warm(runner,factor,warm_sha)
    term = raw.termination_manager
    arm = raw.scene['robot'].actuators['panda_arm']
    action = raw.action_manager.get_term('arm_action')
    assert list(action._joint_names) == [f'panda_joint{i}' for i in range(1,8)]
    vel = arm.actuator_velocity_limit
    runtime = vel * arm.damping / (arm.stiffness * action._scale)
    torch.testing.assert_close(runtime, limits(env.device, 1.).expand_as(runtime))
    cap = runtime[0].clone()*factor if factor else None
    observer=None
    if warm_sha:
        from warm_monitor import Tracker
        observer=Tracker(raw.cfg.seed,runtime[0]*.9)
    diagnostics=None
    if os.getenv('NIST_SEARCH'):
        from search_trial import Diagnostics
        diagnostics=Diagnostics(runner,runtime)
    scored=diagnostics is not None and diagnostics.trial.name in SCORED
    pending = {}
    ticks = 0
    last = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    counts = torch.zeros(5, dtype=torch.long, device=env.device)

    def stage(path, infos=None):
        if not primary:
            raise RuntimeError('Only rank zero may stage a checkpoint')
        path = Path(path)
        if path in pending:
            return
        temp = path.with_suffix('.unverified')
        if path.exists() or temp.exists():
            raise FileExistsError(path)
        save(str(temp), infos)
        pending[path] = (temp, ticks)
        print('STAGED', path, ticks, flush=True)

    def check():
        # All ranks call this at every update and on each tail step, even
        # though only rank zero has a SummaryWriter and stages files.
        totals = counts.clone()
        watermark = last.min()
        if multi:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            dist.all_reduce(watermark, op=dist.ReduceOp.MIN)
        if totals[0].item():
            raise RuntimeError('SOLVER_FAULT: discard all unverified updates and stop')
        if pending:
            minimum = watermark.item()
            for path,(temp, cutoff) in list(pending.items()):
                if minimum >= cutoff:
                    os.replace(temp,path)
                    del pending[path]
                    print('VERIFIED',path,cutoff,ticks,flush=True)

        return totals, watermark.item()

    official = os.getenv('NIST_REWARD') in ('five-official','five-failure')
    penalty=None
    if os.getenv('NIST_REWARD')=='five-failure':
        from failure_only import Ledger
        penalty=Ledger(env,alg)
    target=None
    online=None
    blend=None
    cover=None
    joint=os.getenv('NIST_COMBINED')=='1'
    midpoint=os.getenv('NIST_HALF')=='1'
    light=os.getenv('NIST_LIGHT')=='1'
    if light and (joint or not multi or os.getenv('NIST_REWARD')!='five-official'
                  or os.getenv('NIST_RISK_MODE') not in ('control','tree') or midpoint):
        raise ValueError('Lightweight safety experiments require uniform, distributed training')
    if joint and (not official or not multi or os.getenv('NIST_RISK_MODE')!='tree'):
        raise ValueError('Joint training requires a distributed target tree')
    if midpoint and not joint:
        raise ValueError('Midpoint snapshots are only configured for joint runs')
    loss=os.getenv('NIST_PPO_REDUCTION','draw')
    if loss not in ('draw','loss') or (loss=='loss' and
        (not official or not os.getenv('NIST_TARGET_DIR') or (not light and os.getenv('NIST_RISK_MODE')!='tree'))):
        raise ValueError('Full loss reduction requires target recursive PPO or its unit control')
    if official:
        reset_info = raw.event_manager.get_term_cfg('reset_strategies').func
        target=getattr(reset_info,'target_training',None)
        raw._five_metrics = torch.zeros(5,5,device=env.device,dtype=torch.float64)
        family = torch.zeros(7,5,device=env.device,dtype=torch.float64)

        from risk_window import RiskWindow
        if light:
            assert target is not None and not target.combined and loss=='loss'
            assert torch.equal(target.draw.ratio,torch.ones_like(target.draw.ratio))
            assert hasattr(reset_info,'split_net')==(target.mode=='tree')
            if scored and diagnostics.trial.name in BLENDS:
                from blend_starts import BlendStarts
                blend=target.draw
                assert target.mode=='tree' and isinstance(blend,BlendStarts)
                assert blend.method==diagnostics.trial.name
            if diagnostics is not None and diagnostics.trial.name in ONLINE:
                from online_starts import OnlineStarts
                online=target.draw
                assert target.mode=='control' and isinstance(online,OnlineStarts)
            from branch_bootstrap import truncate
        if joint:
            from branch_bootstrap import truncate
            assert target is not None and target.combined
        risk_window = RiskWindow(env.device,getattr(reset_info,'risk_support',None),
                                 max_weight=(blend.max_weight if blend is not None else
                                             online.max_weight if online is not None else (2.25 if joint else 2.)))
        draws = None
        if hasattr(reset_info,'episode_ratio'):
            from risk_draw import RiskDraw
            if alg.actor.is_recurrent or alg.critic.is_recurrent:
                raise ValueError('Risk draws require feedforward policies')
            if target is not None:
                from risk_coverage import Coverage
                path=target.folder/f'coverage-{target.mode}-{raw.cfg.seed}.pt'
                cover=Coverage(alg.storage,path,loss=='loss')
                event('PPO_REDUCTION',raw.cfg.seed,loss,'rollout',flush=True)
                if loss=='loss':
                    from weighted_ppo import validate,update as weighted_update
                    validate(alg)
                    update=lambda:weighted_update(alg)
            draws = RiskDraw(alg.storage, int(raw.cfg.seed)+910000,coverage=cover,loss=loss=='loss')
            alg.storage.mini_batch_generator = draws.batches
        visits = torch.zeros(2, reset_info.state_cell_indices.numel(), device=env.device, dtype=torch.long)

    trace=None
    if scored or online is not None:
        from advantage_trace import Trace
        trace=Trace(target.folder,diagnostics.trial,raw.cfg.seed,alg.storage)
    if loss=='loss' and cover is None:
        raise RuntimeError('Missing full-coverage audit')
    splitter=None
    if official and hasattr(reset_info,'split_net'):
        if alg.storage.num_transitions_per_env!=32:
            raise ValueError('Expected 32-step rollouts')
        from split_plan import plan,transfer
        from clone_state import Clone
        tree=getattr(reset_info,'recursive_split',False)
        if scored:
            from score_audit import ScoreAudit
            from score_split import SWEEP
            assert tree and light and cover is not None and diagnostics.pool is not None
            audit=ScoreAudit(env.num_envs,env.device,os.environ['NIST_SPLIT_AUDIT'],
                             32*diagnostics.trial.updates,diagnostics.trial.name)
            audit.slots=target.slots
            event('SCORE_TREE',raw.cfg.seed,SWEEP,'fan 8 leaves 32 period 1 coin',int(raw.cfg.seed)+820000)
        elif tree:
            if light:
                from functools import partial
                from light_split import plan as light_plan,transfer as tree_transfer,LightAudit,schedule,banner
                name=diagnostics.trial.name if diagnostics is not None else None
                light_period,quota=schedule(name)
                tree_plan=partial(light_plan,quota=quota)
                TreeAudit=partial(LightAudit,method=name)
            else:
                from tree_split import plan as tree_plan, transfer as tree_transfer, TreeAudit
            from tree_slots import SlotAudit
            audit=TreeAudit(env.num_envs,env.device,os.getenv('NIST_SPLIT_AUDIT'))
            audit.slots=(target.slots if target else SlotAudit(reset_info.state_cell_indices,reset_info.state_tag_names))
            if light:
                from survival_returns import SurvivorReturns
                from protected_pool import PROTECTED, RETAINED, Protection
                if name in PROTECTED:
                    audit.protection=Protection(name)
                    event('PROTECT_POOL',raw.cfg.seed,name,'safety+timeout')
                if name in RETAINED:
                    audit.retained=diagnostics.pool
                    assert isinstance(audit.retained,SurvivorReturns)
                    event('SURVIVOR_PREFIX',raw.cfg.seed,name,'4/3')
                from temporal_rank import TemporalRank, TIMED
                if name in TIMED:
                    model=Path(os.environ['NIST_BRANCH_CAUSE']).with_name('StableAhead8.pt')
                    audit.temporal=TemporalRank(name,model,env.device)
                    rec=audit.temporal.fields
                    event('TEMPORAL',raw.cfg.seed,name,rec['model'],rec['calibration'])
                event('LIGHT_TREE',raw.cfg.seed,banner(light_period,quota),int(raw.cfg.seed)+820000,flush=True)
            else:
                print('TREE_START',raw.cfg.seed,'tiers 8 4 2','floor 0.0625',flush=True)
        else:
            from split_audit import SplitAudit
            audit=SplitAudit(env.num_envs,env.device,os.getenv('NIST_SPLIT_AUDIT'))
        splitter=Clone(raw)
        act=alg.act
        coin=torch.Generator(device=env.device).manual_seed(int(raw.cfg.seed)+820000)
        branches=cuts=0
        period=1 if scored else (light_period if light else (8 if joint else 32))
        def branch_act(obs):
            nonlocal branches,cuts
            if ticks>0 and ticks%period==0:
                cloud=obs['perception'].reshape(env.num_envs,768,3)[:,::16].flatten(1)
                features=torch.cat((obs['policy'],cloud),1)
                probabilities=reset_info.split_net(features).softmax(1)
                scores=probabilities[:,1]
                if light and tree and not scored and audit.temporal is not None:
                    scores=audit.temporal.score(features,scores)
                weight=reset_info.episode_ratio
                if scored:
                    branches+=audit.apply(ticks,reset_info,raw.episode_length_buf,scores,coin,
                                          splitter,obs,cover,diagnostics.pool,last)
                elif tree:
                    task=reset_info.sampled_cells%5
                    age=raw.episode_length_buf
                    origin=target.draw.ratio[reset_info.sampled_slots.long()] if joint else None
                    options={}
                    if light and audit.protection is not None:
                        options['low_score']=audit.protection.score(probabilities)
                    p=tree_plan(task,age,weight,scores,coin,origin=origin,**options)
                    if light:
                        audit.inspect(p)
                    if len(p.src):
                        if joint:
                            torch._assert_async((origin[p.dst]==origin[p.keep]).all(),'unequal roulette mass')
                            before=(origin*weight).double().sum()
                        if joint or light:
                            cuts+=truncate(alg,obs,p.dst,ticks,period)
                            if diagnostics is not None and diagnostics.pool is not None:
                                diagnostics.pool.record(ticks,p)
                        if light:
                            ids=audit.open(ticks,task,age,scores,weight,p,reset_info.sampled_slots)
                        else:
                            ids=audit.open(ticks,task,age,scores,weight,p)
                        splitter.copy(p.src[p.owner],p.dst,obs)
                        if cover is not None:
                            cover.copy(p.src[p.owner],p.dst)
                        tree_transfer(weight,last,p)
                        audit.check_transfer(weight,ids,reset_info.sampled_slots)
                        if joint:
                            ratio=target.draw.ratio[reset_info.sampled_slots.long()]
                            torch._assert_async(before==(weight*ratio).double().sum(),'joint mass changed')
                        branches+=len(p.dst)
                else:
                    src,dst,keep=plan(reset_info.sampled_cells%5,raw.episode_length_buf,weight,scores,coin)
                    if len(src):
                        audit.open(ticks,reset_info.sampled_cells%5,raw.episode_length_buf,scores,src,dst,keep)
                        splitter.copy(src,dst,obs)
                        if cover is not None:
                            cover.copy(src,dst)
                        transfer(weight,last,src,dst,keep)
                        branches+=len(src)
                if ticks%3200==0 or ticks==period:
                    by_rank = split_totals(branches, env.device, multi)
                    if primary:
                        print("SPLIT_TOTAL", ticks, sum(by_rank), by_rank, flush=True)
            return act(obs)
        alg.act=branch_act

    tail = False
    def guarded(actions):
        nonlocal ticks
        if diagnostics is not None and not tail:
            diagnostics.record(actions)
        sent = execute(actions,cap)
        if official:
            cells = reset_info.sampled_cells.long().clone()
            slots = reset_info.sampled_slots.long().clone()
            # Snapshot before auto-reset can overwrite completed lanes.
            ratio = getattr(reset_info,'episode_ratio',None)
            lineage = ratio.clone() if ratio is not None else torch.ones_like(cells,dtype=torch.float32)
            w = lineage*target.draw.ratio[slots] if joint else lineage
            if blend is not None and not tail:
                w=lineage*blend.origin(slots,raw.episode_length_buf)
        if (target is not None or (splitter is not None and tree)) and not tail:
            tree_age=raw.episode_length_buf.clone()
            if target is not None and not ticks:
                assert not tree_age.any() and torch.equal(slots.cpu(),target.first.long())
        if online is not None and not tail:
            receipts=online.tickets.clone()
        out = step(sent)
        ticks += 1
        if ticks == 1:
            ids = term.get_term_cfg('abnormal').func._joint_ids
            soft = raw.scene['robot'].data.soft_joint_vel_limits.torch[:,ids]
            torch.testing.assert_close(soft, vel.expand_as(soft))
            print('SOFT',soft[0].tolist(),flush=True)
        done = out[2].bool()
        if official:
            fail = term.get_term('abnormal') | term.get_term('assembly_contact_force') | term.get_term('oob')
            success = term.get_term('success')
            if penalty is not None and not tail:
                penalty.record(out,fail,success,term.get_term('solver_fault'))
            risk_window.add(cells,w,done,success & ~fail,slots)
            if draws is not None and not tail:
                draws.record(cells,w,done & ~(success & ~fail))
                if cover is not None:
                    cover.record(ticks,slots,done,fail)
                    if online is not None:
                        online.observe(ticks,slots,tree_age,w,done,done & ~(success & ~fail),fail,receipts)
            stats = torch.stack([torch.ones_like(done), done, success & ~fail, fail, success],1).float()
            # Fifth column is the unpenalized binary success count under the official reward.
            raw._five_metrics.add_(((cells%5)[:,None]==torch.arange(5,device=env.device)).float().T @ stats)
            visits.scatter_add_(1, slots.expand(2, -1), torch.stack((done, success & ~fail)).long())
            family.add_((cells[:,None]==(4+5*torch.arange(7,device=env.device))).float().T @ stats)
        if target is not None and not tail and (splitter is None or not tree):
            # Only tree segments use the three lineage groups in SlotAudit.
            # The guided arm's per-slot importance ratio is recorded separately.
            target.slots.add(slots,cells%5,torch.ones_like(w),tree_age,done,done & ~(success & ~fail),
                             fail,term.get_term('assembly_contact_force'))
        if splitter is not None:
            if not tail:
                failure=done & ~(success & ~fail)
                if scored:
                    audit.record(ticks,cover.roots[(ticks-1)%32],slots,cells%5,tree_age,lineage,done,
                                 failure,fail,term.get_term('assembly_contact_force'),reset_info.sampled_slots)
                    if blend is not None:
                        audit.mass[ticks-1]=w.double().sum()
                        blend.observe(ticks,audit.ends,audit.n)
                elif tree:
                    audit.add(ticks,cells%5,lineage,done,failure,fail)
                    audit.slots.add(slots,cells%5,lineage,tree_age,done,done & ~(success & ~fail),
                                    fail,term.get_term('assembly_contact_force'))
                else:
                    audit.add(ticks,cells%5,w,done,failure)
            splitter.restore(done)
            reset_info.episode_ratio.masked_fill_(done,1.)
        last.masked_fill_(done,ticks)
        counts.add_(torch.stack([term.get_term('solver_fault').sum(), done.sum(),
                                 term.get_term('abnormal').sum(),term.get_term('success').sum(),
                                 (sent!=actions).any(-1).sum()]))
        return out

    def guarded_update():
        totals, _ = check()
        if primary:
            print('AUDIT', ticks, totals.tolist(), 'lr', alg.learning_rate, flush=True)
        if penalty is not None and (ticks==32 or ticks%3200==0):
            penalty.report(ticks,multi)
        if hasattr(raw, "_five_metrics") and ticks % 3200 == 0:
            flush_window(raw._five_metrics, ticks, multi, primary)
            if official:
                risk_window.flush(ticks,multi,primary)
                if splitter is not None:
                    audit.flush(ticks,multi,primary)
                from slot_stats import rj_coverage
                coverage = rj_coverage(reset_info.state_cell_indices, visits, family)
                if multi:
                    # Independent rank-local banks. Never combine slot IDs across ranks.
                    print('RJ_LOCAL', dist.get_rank(), ticks, family.tolist(), coverage, flush=True)
                    dist.all_reduce(family, op=dist.ReduceOp.SUM)
                if primary:
                    print('RJ_WINDOW', ticks, family.tolist(), flush=True)
                if coverage is None:
                    print('RJ_SLOTS_MISMATCH', ticks, dist.get_rank() if multi else 0, 'discard coverage for this window', flush=True)
                elif not multi:
                    print('RJ_SLOTS', ticks, coverage, flush=True)
                visits.zero_()
                family.zero_()
            if ticks % 16000 == 0:
                from slot_stats import snapshot
                reset = raw.event_manager.get_term_cfg('reset_strategies').func
                if multi:
                    print('FIVE_LOCAL', dist.get_rank(), ticks, snapshot(reset), flush=True)
                else:
                    print('FIVE_SLOTS', ticks, snapshot(reset), flush=True)
        if diagnostics is not None:
            diagnostics.flush(ticks)
        if observer is not None:
            observer.collect(alg.storage)
        if trace is not None:
            trace.read(ticks,alg.storage,draws)
            if diagnostics.trial.name=='rms':
                online.after_returns(ticks,trace.data[:trace.n])
        result = update()
        if observer is not None:
            observer.after(ticks,alg.actor,result)
        if official and draws is not None:
            draws.finish_update(ticks,multi,primary)
        if midpoint and ticks==32000:
            folder=target.folder/'half'
            folder.mkdir(exist_ok=True)
            target.save(ticks,folder=folder)
            cover.save(ticks,folder=folder)
            audit.save(ticks,dist.get_rank(),folder=folder)
            joint_counts(ticks)
        return result

    def joint_counts(tick):
        by_rank=split_totals(branches,env.device,multi)
        cut_counts=split_totals(cuts,env.device,multi)
        if primary:
            print('JOINT_COUNTS',tick,by_rank,cut_counts,flush=True)

    @torch.inference_mode()
    def finish():
        nonlocal tail
        tail = True
        cutoff = ticks
        if penalty is not None and ticks%3200:
            penalty.report(ticks,multi)
        if trace is not None:
            trace.save(ticks)
        if joint or (light and splitter is not None):
            joint_counts(ticks)
        if target is not None:
            target.save(ticks)
            if cover is not None:
                cover.save(ticks)
        if splitter is not None:
            audit.save(ticks,dist.get_rank() if multi else 0)
            by_rank = split_totals(branches, env.device, multi)
            if primary:
                print("SPLIT_FINAL", ticks, sum(by_rank), by_rank, flush=True)
        staged = torch.tensor(int(any(t == cutoff for _,t in pending.values())), device=env.device)
        if multi:
            dist.broadcast(staged, src=0)
        if not staged.item():
            raise RuntimeError('Missing staged final checkpoint')
        obs = env.get_observations()
        for _ in range(int(env.max_episode_length)+1):
            totals, minimum = check()
            if primary and ticks == cutoff:
                print('TRAIN_END',ticks,totals.tolist(),flush=True)
            if minimum >= cutoff:
                if multi:
                    dist.barrier()
                return
            obs = guarded(alg.actor(obs, stochastic_output=True))[0]
        raise RuntimeError('Unresolved episode at horizon')

    runner.save = stage
    env.step = guarded
    alg.update = guarded_update
    return finish

"""Frozen, fixed-count experiment for the evaluation initial-state distribution."""
import torch
from adaptive_reset import high_risk
from risk_start import probe
from fork_panel import outcomes
from target_reset import TestStarts
from frozen_harvest import begin
from tree_split import plan,transfer
from guard import execute

MODES=('control','tree','guided')
PER_TASK=8192


def selection(tasks,k):
    """Keep the first k starts per task, including starts killed by roulette."""
    wanted=torch.zeros_like(tasks,dtype=torch.bool)
    for j in range(5):
        ids=torch.where(tasks==j)[0][:k]
        assert len(ids)==k
        wanted[ids]=True
    return wanted[:int(torch.where(wanted)[0][-1])+1]


def one(clone,actor,net,step,cool,seed,mode,high,cap,horizon,k,*,diagnostic=None):
    env,acc=clone.env,clone.acc
    n=env.num_envs
    zeros=torch.zeros(n,dtype=torch.long,device=env.device)
    assert mode in (*MODES,'combo')
    joint=mode=='combo'
    proposal=high if mode in ('guided','combo') else None
    mix=1/9 if joint or diagnostic else .5
    if diagnostic:
        assert diagnostic in ('reset','forward','self','branch','joint')
        assert mode==dict(branch='tree',joint='combo').get(diagnostic,'guided')
        born=zeros.clone()
    tape=TestStarts(acc.state_cell_indices,seed+27000,proposal,mix=mix)
    issued=tape.draw(65536)
    wanted=selection(tape.task[issued],k)
    cutoff=len(wanted)
    issued=issued[:cutoff].clone()
    sampler=TestStarts(acc.state_cell_indices,seed+27000,proposal,mix=mix)
    ticket=zeros.clone()
    original=sampler.attach(acc,ticket,record_weight=not joint)
    rows=[]
    pairs=[]
    cap_count=copies=events=repeats=0
    age=clone.raw.episode_length_buf
    gen=torch.Generator(device=env.device).manual_seed(seed+28000)
    try:
        obs,sig=begin(clone,seed,None)
        assert torch.equal(acc.sampled_slots.long(),issued[:n]) and sampler.total==n
        print('CALIBRATE_START',mode,k,cutoff,sig,flush=True)
        w=acc.episode_ratio if mode=='guided' else torch.ones(n,device=env.device)
        end=None
        for t in range(8192):
            if diagnostic in ('forward','self') and t and t%8==0:
                if diagnostic=='forward':
                    clone.raw.scene.write_data_to_sim()
                    clone.raw.sim.forward()
                else:
                    active=torch.where(age>0)[0]
                    clone.copy(active,active,obs)
            if mode in ('tree','combo') and t and t%(8 if joint or diagnostic else 32)==0:
                cloud=obs['perception'].reshape(n,768,3)[:,::16].flatten(1)
                score=net(torch.cat((obs['policy'],cloud),1)).softmax(1)[:,1]
                origin=sampler.ratio[acc.sampled_slots.long()] if joint else None
                p=plan(acc.sampled_cells%5,age,w,score,gen,origin=origin)
                if len(p.dst):
                    pairs.append(torch.stack((ticket[p.dst],ticket[p.keep]),1))
                    old=w.double().sum()
                    if joint:
                        torch._assert_async((origin[p.dst]==origin[p.keep]).all(),'unmatched low pair')
                        before=(w*origin).double().sum()
                    copies+=len(p.dst)
                    events+=len(p.src)
                    repeats+=(w[p.src]<1).long().sum()
                    clone.copy(p.src[p.owner],p.dst,obs)
                    if diagnostic:
                        born[p.dst]=born[p.src[p.owner]]
                    transfer(w,ticket,p)
                    torch._assert_async(old==w.double().sum(),'mass mismatch')
                    if joint:
                        after=(w*sampler.ratio[acc.sampled_slots.long()]).double().sum()
                        torch._assert_async(before==after,'joint mass mismatch')
            slots=acc.sampled_slots.clone()
            roots=ticket.clone()
            weight=w*sampler.ratio[slots.long()] if joint else w.clone()
            lengths=age.long().clone()+1
            if diagnostic:
                torch._assert_async((lengths==t+1-born).all(),'age and physical step count disagree')
            a=actor(obs,stochastic_output=True)
            sent=execute(a,cap)
            cap_count+=(sent!=a).any(-1).long().sum()
            obs,done,flags=step(env,sent)
            fault,bad=outcomes(flags)
            if diagnostic:
                born.masked_fill_(done,t+1)
                torch._assert_async((done | (lengths<horizon)).all(),'overlong trajectory')
            torch._assert_async(~fault.any(),'solver fault in calibration')
            code=torch.stack((roots,slots,lengths,weight.double(),bad,flags[:,1:4].any(1)),1)
            rows.append(code[done])
            clone.restore(done)
            if mode!='guided':
                w.masked_fill_(done,1.)
            if sampler.total>=cutoff and end is None:
                end=t+1+horizon
            if (t+1)%320==0:
                print('CALIBRATE',mode,t+1,sampler.total,cutoff,copies,flush=True)
            if (t+1)%64==0:
                cool()
            if t+1==end:
                assert (ticket>=cutoff).all()
                break
        else:
            raise RuntimeError('incomplete calibration')
    finally:
        acc._sampler.reset=original
    data=torch.cat(rows).cpu()
    assert len(data)==sampler.total-n
    return dict(ticks=end,total=sampler.total,signature=sig,observations=data,
                pairs=torch.cat(pairs).cpu() if pairs else torch.empty(0,2,dtype=torch.long),
                issued=issued.cpu(),wanted=wanted.cpu(),p=sampler.p.cpu(),q=sampler.q.cpu(),
                copies=copies,events=events,repeats=int(repeats),cap_count=int(cap_count))


def run(clone,actor,net,step,cool,folder,cfg,cap,branch=None,branch_sha=None):
    assert cfg['matching_material_rows']==cfg['reference_rows']>0
    assert cfg['factor']==.9 and cfg['horizon']==375 and cfg['n']==2560
    cfg={k:v for k,v in cfg.items() if k not in ('warmup','ticks','copies','fresh','sensitivity_slots')}
    cfg.update(per_task=PER_TASK,source_sampler='test_distribution',draw_seed=cfg['seed']+27000,
               coin_seed=cfg['seed']+28000,actor_seed=cfg['seed']+24000)
    cells=clone.acc.state_cell_indices
    scores=probe(clone.env,clone.acc,net)
    _,high=high_risk(cells,scores)
    run_seed=cfg['seed']
    if folder.name=='calibrationRepeat53':
        from state_risk import load
        from matched import sha
        assert branch is None and branch_sha is None
        source=folder.with_name('calibration53')/'control.pt'
        prior=load(source)
        assert prior['cfg']==cfg and torch.equal(cells.cpu(),prior['cells'])
        # Copy the original proposal exactly, even if probing varies slightly.
        high=prior['high'].to(cells.device)
        run_seed+=100000
        cfg.update(reference_cohort=sha(source),run_seed=run_seed,draw_seed=run_seed+27000,
                   coin_seed=run_seed+28000,actor_seed=run_seed+24000)
    sig=None
    if branch is not None:
        assert branch_sha and branch_sha!=cfg['classifier']
    for mode in (MODES if branch is not None else ('control','guided')):
        score_sha=branch_sha if mode=='tree' else cfg['classifier'] if mode=='guided' else None
        path=folder/f'{mode}.pt'
        if path.exists():
            data=torch.load(path,map_location='cpu',weights_only=True)
            assert data['cfg']==cfg and data['mode']==mode and torch.equal(cells.cpu(),data['cells'])
            assert data['score_sha']==score_sha
            high=data['high'].to(cells.device)
        else:
            cool()
            scorer=branch if mode=='tree' else net
            result=one(clone,actor,scorer,step,cool,run_seed,mode,high,cap,cfg['horizon'],PER_TASK)
            data=dict(cfg=cfg,cells=cells.cpu(),mode=mode,score_sha=score_sha,high=high.cpu(),**result)
            with path.open('xb') as f:
                torch.save(data,f)
        if mode=='control':
            sig=data['signature']
        if mode=='tree':
            assert sig==data['signature']
        print('CALIBRATE_DONE',mode,data['ticks'],data['total'],data['copies'],flush=True)
    print('CALIBRATE_COMPLETE' if branch is not None else 'CALIBRATE_BASE',PER_TASK,flush=True)

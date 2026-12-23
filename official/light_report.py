"""Audit paired long training, uniform resets and limited safety splits."""
from ast import literal_eval
import json
from pathlib import Path
import sys
import numpy as np
import torch

from admitted_mass import coefficient_stats
from search_trial import SCORED,ONLINE,BLENDS
from joint_compare import verified
from light_split import FIELDS, BUCKET, TWELFTHS, TUNED, schedule, banner
from risk_coverage import FIELDS as COVERAGE
from state_risk import load, digest, check_disjoint
from target_reset import probabilities
from tree_slots import summarize_slots

START='95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
SAFETY='426e2dbb4927af0f1f3024757a50d9baf0def03afa06d49e68872fe370099ea2'
N=4096
STEPS=2*N*32


def stem(arm,smoke=False):
    assert arm in ('control','tree')
    name='Control' if arm=='control' else 'Light'
    return ('smokeLong'+name+'A' if smoke else 'Long'+name+'StableA')


def checkpoint(path,updates,entropy=.006):
    """Verify training configuration, optimizer and policy telemetry on both arms."""
    assert path.name==f'model_{53000+updates}.pt'
    params=path.parent/'params'
    agent=(params/'agent.yaml').read_text().splitlines()
    env=(params/'env.yaml').read_text()
    assert 'is_finite_horizon: false' in env.splitlines() and 'episode_length_s: 14.0' in env.splitlines()
    rewards=env.split('\nrewards:\n',1)[1].split('\nterminations:',1)[0].splitlines()
    assert [v.strip() for v in rewards if v.startswith('  ') and not v.startswith('   ')]==[
        'action_l2:','action_rate_l2:','joint_effort:','early_termination:','success_reward:','solver_fault_reward:']
    assert [float(v.split()[-1]) for v in rewards if v.startswith('    weight:')]==[
        -.0001,-.0001,-.0001,-.01,25.,1.]
    for s in ('gamma: 0.995','lam: 0.9',f'entropy_coef: {entropy}','desired_kl: 0.01',
              'num_learning_epochs: 5','num_mini_batches: 4','schedule: adaptive'):
        assert agent.count('  '+s)==1,s
    d=load(path)
    assert d['iter']==53000+updates
    count=8388739072+STEPS*updates
    for k in ('actor_state_dict','critic_state_dict'):
        state=d[k]
        assert int(state['obs_normalizer.count'])==count and all(torch.isfinite(v).all() for v in state.values())
    steps=[int(v['step']) for v in d['optimizer_state_dict']['state'].values()]
    assert steps==[20*(53001+updates)]*45
    std=d['actor_state_dict']['distribution.std_param'].flatten().double()
    assert std.shape==(8,) and (std>0).all()
    return dict(sha=digest(path),observations=count,optimizer_steps=steps[0],
                std=std.tolist(),arm_std=float(std[:7].mean()),gripper_std=float(std[7]))


def forks(data,rank,ticks,cells,slots,method=None):
    period,quota=schedule(method)
    assert data['rank']==rank and data['ticks']==ticks
    assert data['fields']==list(FIELDS) and data['bucket_fields']==list(BUCKET)
    assert data['twelfths']==list(TWELFTHS)
    assert torch.equal(data['slot_totals']['counts'],slots['counts'])
    rows=data['rows'].numpy()
    assert len(rows) and rows.shape[1]==8 and np.isfinite(rows).all()
    assert (rows[:,[0,1,2,3,4,5,7]]%1==0).all()
    tick,t,age,slot,fan,before,_,copies=rows.astype(np.int64).T
    assert ((tick>0)&(tick<ticks)&(tick%period==0)).all() and (np.diff(tick)>=0).all()
    assert ((age>0)&(age<350)&(age<=tick)).all() and ((slot>=0)&(slot<len(cells))).all()
    assert np.array_equal(cells.numpy()[slot]%5,t) and ((rows[:,6]>=0)&(rows[:,6]<=1)).all()
    assert np.isin(before,[6,12]).all() and np.isin(fan,[2,4]).all()
    assert (before>=3*fan).all() and (copies==fan-1).all()
    counts=data['counts'].numpy()
    assert counts.shape==(5,6) and (counts>=0).all()
    expected=np.stack([np.bincount(t,weights=v,minlength=5) for v in
                       (np.ones(len(t)),fan==4,before==6,copies,copies*(tick%32!=0))],1)
    np.testing.assert_array_equal(expected,counts[:,1:])
    assert (counts[:,1]*quota<=counts[:,0]).all() and (counts[:,2]*(4*quota)<=counts[:,0]).all()
    assert counts[:,0].sum()<=N*(ticks//period-1)
    if method in TUNED or 'per_check' in data:
        assert (data['period'],data['quota'])==(period,quota)
        sizes=data['per_check'].numpy()
        assert sizes.shape==(ticks//period-1,5) and sizes.dtype==np.int64
        assert (sizes>=0).all() and (sizes.sum(1)<=N).all()
        assert np.array_equal(sizes.sum(0),counts[:,0])
        key=(tick//period-1)*5+t
        for mask,d in [(fan>=2,quota),(fan==4,4*quota)]:
            actual=np.bincount(key[mask],minlength=sizes.size)
            assert (actual<=sizes.ravel()//d).all()
    dropped=data['dropped'].numpy()
    assert dropped.shape==(4,) and (dropped>=0).all() and dropped.sum()==copies.sum()
    bucket=data['bucket'].numpy()
    assert bucket.shape==(4,5,4) and (bucket>=0).all() and (np.diff(bucket,axis=2)<=0).all()
    v=slots['counts'].numpy()
    by_group=np.stack((bucket[:2].sum(0),bucket[2],bucket[3]))
    for j in range(5):
        np.testing.assert_array_equal(by_group[:,j],v[:,cells.numpy()%5==j,:4].sum(1))
    # A copy is never split or overwritten a second time as a low lane.
    # Each new survivor can terminate at most once, or be present at cutoff.
    open_low=3*copies.sum()-bucket[3,:,1].sum()
    open_high=copies.sum()+(before==12).sum()-bucket[:2,:,1].sum()
    assert open_low>=0 and open_high>=0 and open_high+open_low<=N
    return dict(eligible=int(counts[:,0].sum()),events=len(rows),four=int((fan==4).sum()),
                repeated=int((before==6).sum()),copies=int(copies.sum()),cuts=int(copies[tick%32!=0].sum()),
                drop_positions=dropped.tolist(),mean_score=float(rows[:,6].mean()),
                open_survivors=int(open_low),open_children=int(open_high)),bucket


def billing(data,rank,ticks,mode,slots):
    assert data['fields']==list(COVERAGE) and data['ticks']==ticks and data['n']==N and data['loss']
    step=data['step_draws'].numpy()
    assert step.shape==(ticks//32,3) and (step[:,1]==N*32).all()
    rows=data['rows'].numpy().copy()
    assert len(rows) and rows.shape[1]==7 and np.isfinite(rows).all()
    j,root,slot,safe,w,normalized,unused=rows.T
    assert (rows[:,[0,1,2,3,6]]%1==0).all() and (np.diff(j)>0).all()
    assert ((0<=root)&(j<ticks*N)&(root//N<=j//N)&(j//N-root//N<350)).all()
    assert np.isin(safe,[0,1]).all() and ((j//N-root//N==349)|(safe==1)).all()
    assert ((0<=slot)&(slot<8192)&(w>0)&(normalized>0)&(unused>=0)).all()
    assert (np.abs(unused-normalized)<1+1e-9).all()
    factor=normalized/w
    same=(j[1:]//(N*32)==j[:-1]//(N*32))
    assert (np.abs(np.diff(factor)[same])<1e-12).all()
    assert np.isin(w,(np.asarray(TWELFTHS,dtype=np.float32)/12).astype(float)).all()
    order=root.argsort()
    assert ((np.diff(root[order])!=0)|(np.diff(slot[order])==0)).all()
    _,inv,size=np.unique(root,return_inverse=True,return_counts=True)
    assert size.max()<=4
    units=np.bincount(inv,weights=np.rint(w*12))
    assert ((units<=12)|((units==16)&(size==1))).all()
    if mode=='control':
        assert size.max()==1 and (w==1).all() and (normalized==1).all() and (unused==1).all()
    group=(w>=1).astype(int)+(w>1).astype(int)
    key=group*8192+slot.astype(int)
    for k,sel in ((2,np.ones(len(slot),dtype=bool)),(3,safe==1)):
        assert np.array_equal(np.bincount(key[sel],minlength=3*8192),slots['counts'][:,:,k].numpy().flatten())
    rows[:,1]+=rank*(ticks+1)*N
    rows[:,2]+=rank*8192
    return rows


def audit_rank(root,arm,seed,rank,ticks,bank,smoke,*,trial=None):
    folder=root/('longCheck' if smoke else 'longRun')
    origin=trial.catalogs[rank] if trial is not None else seed
    cat=f'catalog-{origin}.pt'
    ref=root/('checkA' if smoke else 'runA')
    if trial is not None:
        folder=trial.folder(root)
        ref=trial.reference(root)
    assert digest(ref/cat)==digest(folder/cat)
    catalog=load(folder/cat)
    assert catalog['seed']==origin
    check_disjoint(catalog,bank)
    path=folder/f'{arm}-{seed}.pt'
    a=load(path)
    assert a['ticks']==ticks and a['mode']==arm and a['seed']==seed
    assert a['bank']==digest(ref/cat) and a['material']==catalog['material']
    prior=load(ref/f'control-{origin}.pt')
    if trial is not None and trial.offset:
        assert origin==66+rank and seed!=origin
        assert len(a['initial'])==64 and a['first'].shape==(N,)
        assert prior['initial']!=a['initial'] and not torch.equal(a['first'],prior['first'])
        if arm=='tree':
            peer=load(trial.control.folder(root)/f'control-{seed}.pt')
            assert peer['initial']==a['initial'] and torch.equal(a['first'],peer['first'])
    else:
        assert prior['initial']==a['initial'] and torch.equal(a['first'],prior['first'])
    assert a['proposal'] is None
    cells=catalog['cells']
    assert len(cells)==8192 and torch.equal(cells,a['slots']['cells'])
    p,q=probabilities(cells)
    online=trial is not None and trial.name in ONLINE
    scored=trial is not None and trial.name in SCORED
    draws=a['draw_summary']
    assert draws['seed']==seed+760000
    torch.testing.assert_close(a['p'],p,rtol=1e-11,atol=1e-13)
    if not online and not (scored and trial.name in BLENDS):
        torch.testing.assert_close(a['q'],q,rtol=1e-11,atol=1e-13)
        assert torch.equal(a['p'],a['q']) and draws['min_w']==draws['max_w']==1.
    assert draws['total']==int(a['draws'].sum())
    assert (a['draws']>=torch.bincount(a['first'].long(),minlength=8192)).all()
    raw=a['slots']['counts']
    by_group,_=summarize_slots(a['slots'],rank)
    assert int(raw[:,:,0].sum())==N*ticks
    assert draws['total']==N+int(raw[:,:,1].sum())
    coverage=folder/f'coverage-{arm}-{seed}.pt'
    if online:
        from online_report import verify
        assert arm=='control' and not raw[[0,2]].any()
        data=None
        if trial.name=='rms':
            from advantage_trace import FIELDS
            ledger=load(folder/f'advantages-{seed}.pt')
            assert ledger['seed']==seed and ledger['name']==trial.stem and ledger['fields']==list(FIELDS)
            data=ledger['data']
            assert data.shape==(ticks//32,3,32,N)
        history,billed=verify(rank,a,load(coverage),N,data,method=trial.name)
        assert len(history)>1
    elif scored:
        from score_report import verify
        assert arm=='tree'
        side=folder/f'tree-{ticks//32}-{rank}.pt'
        details,bucket,billed=verify(rank,a,load(side),load(coverage),N,trial.name)
    else:
        billed=billing(load(coverage),rank,ticks,arm,a['slots'])
    meta=dict(bank=a['bank'],material=a['material'],initial=a['initial'],seed=seed,
              record=digest(path),coverage=digest(coverage),draws=draws['total'])
    if online:
        meta['history']=history
        from risk_bands import BANDS,verify as verify_band
        if trial.name in BANDS:
            meta['band']=verify_band(root.parent/'rollouts',draws['band_info'],cells,trial.name,a['bank'],seed)
    if arm=='tree':
        if not scored:
            side=folder/f'tree-{ticks//32}-{rank}.pt'
            ledger=load(side)
            details,bucket=forks(ledger,rank,ticks,cells,a['slots'],trial.name if trial else None)
            from protected_pool import PROTECTED, RETAINED, validate as verify_protected
            if trial and trial.name in PROTECTED:
                details['protection']=verify_protected(trial.name,ledger['rows'].numpy(),
                                                       ledger['protection'],ledger['dropped'].numpy())
            else:
                assert 'protection' not in ledger
            from survival_returns import check as verify_retained
            if trial and trial.name in RETAINED:
                details['retained']=verify_retained(ledger['retained'],ledger['rows'].numpy(),N,ticks//32)
            else:
                assert 'retained' not in ledger
            from temporal_rank import TIMED, validate as validate_temporal
            if trial and trial.name in TIMED:
                details['temporal']=validate_temporal(trial.name,ledger['rows'].numpy(),ledger['temporal'])
            else:
                assert 'temporal' not in ledger
            if trial and trial.name in TUNED:
                v=ledger['counts'].numpy()
                z=ledger['per_check'].numpy()
                quota=ledger['quota']
                details['by_task']=[dict(eligible=int(v[j,0]),two=int(v[j,1]-v[j,2]),
                                         four=int(v[j,2]),repeated=int(v[j,3]),copies=int(v[j,4]),
                                         checks=len(z),above_four_cut=int((z[:,j]>=4*quota).sum()),
                                         source_ceiling=int((z[:,j]//quota).sum()),
                                         four_ceiling=int((z[:,j]//(quota*4)).sum()))
                                    for j in range(5)]
        meta.update(split=digest(side),forks=details)
    else:
        assert not raw[[0,2]].any() and (a['draws']>=raw[1,:,1]).all()
        bucket=np.zeros((4,5,4),dtype=np.int64)
        for j in range(5):
            bucket[2,j]=raw[1,cells%5==j,:4].sum(0).numpy()
    assert np.array_equal(bucket.sum(0)[:,:3],by_group.sum(0))
    return meta,bucket,billed


def progress(lines,arm,updates):
    names=['FIVE_WINDOW','RISK_WINDOW','RISK_DRAWS','RISK_TRACE']
    if arm=='tree':
        names.append('LIGHT_BUCKETS')
    if arm=='score':
        names.append('SCORE_BUCKETS')
    groups={}
    for name in names:
        data=[v.split(' ',2) for v in lines if v.startswith(name+' ')]
        assert [int(t) for _,t,_ in data]==list(range(3200,updates*32+1,3200))
        groups[name]=[literal_eval(v) for _,_,v in data]
    for i,win in enumerate(groups['FIVE_WINDOW']):
        a=np.asarray(win)
        assert a.shape==(5,5) and (a>=0).all() and a[:,0].sum()==100*STEPS
        n,d,c,s,f=a.T
        assert ((f>=c)&(f<=c+s)&(c+s<=d)).all()
        risk=groups['RISK_WINDOW'][i]
        assert np.array_equal(np.stack((n,d,d-c),1),[[r['steps'],r['done'],r['failed']] for r in risk])
        assert np.array_equal(np.stack((n,d-c),1)*5,groups['RISK_DRAWS'][i])
        counts=np.asarray(groups['RISK_TRACE'][i])
        assert counts.shape==(100,4) and counts[:,0].sum()==(d-c).sum()
        assert (counts==counts[:,:1]*[1,5,1,1]).all()
        if arm=='score':
            v=np.asarray(groups['SCORE_BUCKETS'][i])
            assert v.shape==(2,5,4) and (v>=0).all() and (np.diff(v,axis=2)<=0).all()
            assert np.array_equal(v.sum(0),np.stack((n,d,d-c,s),1))
        if arm=='tree':
            v=np.asarray(groups['LIGHT_BUCKETS'][i])
            assert v.shape==(4,5,4)
            assert np.array_equal(v.sum(0),np.stack((n,d,d-c,s),1))
            weights=(np.array(TWELFTHS,dtype=np.float32)/12).astype(float)
            np.testing.assert_allclose(weights@v[:,:,0],[r['weighted_steps'] for r in risk],rtol=1e-10)
            np.testing.assert_allclose(weights@v[:,:,2],[r['weighted_failed'] for r in risk],rtol=1e-10)
    return groups


def totals(bucket):
    n,d,b,s=map(int,bucket.sum((0,1)))
    return dict(steps=n,done=d,failed=b,safety=s,timeout=b-s,failed_per_10k=b*10000/n,
                safety_per_10k=s*10000/n,steps_per_completion=n/d)


def summarize_bills(rows):
    out={}
    for name,use in [('any',rows[:,0]>=0),('safety',rows[:,3]==1),('timeout',rows[:,3]==0)]:
        selected=rows[use]
        root,slot=selected[:,1:3].T.astype(np.int64)
        w=selected[:,5].astype(np.float32).astype(np.float64)
        out[name]=coefficient_stats(root,slot,w,None)
    assert out['any']['events']==out['safety']['events']+out['timeout']['events']
    return out


def run(root,arm,updates,*,trial=None):
    if trial is None:
        assert arm in ('control','tree') and updates in (36,6000)
    else:
        assert trial.arm==arm and trial.updates==updates
    ticks=updates*32
    online=trial is not None and trial.name in ONLINE
    scored=trial is not None and trial.name in SCORED
    smoke=updates==36 or ((online or (scored and trial.name in BLENDS)) and updates==128)
    seeds=(966,967) if smoke else (66,67)
    log=Path(stem(arm,smoke)+'.log')
    if trial is not None:
        seeds=trial.seeds
        log=Path(trial.stem+'.log')
    entropy=trial.entropy if trial is not None else .006
    lines=log.read_text().splitlines()
    assert bool(trial)==any(x.startswith('SEARCH_START ') for x in lines)
    start=Path(Path('stable.path').read_text().strip())
    assert digest(start)==START
    from protected_pool import PROTECTED, RETAINED
    pool_log=[f'PROTECT_POOL {s} {trial.name} safety+timeout' for s in seeds] if trial and trial.name in PROTECTED else []
    assert sorted(x for x in lines if x.startswith('PROTECT_POOL '))==sorted(pool_log)
    expected=[f'SURVIVOR_PREFIX {s} {trial.name} 4/3' for s in seeds] if trial and trial.name in RETAINED else []
    assert sorted(x for x in lines if x.startswith('SURVIVOR_PREFIX '))==sorted(expected)
    from temporal_rank import TIMED, metadata
    timing=[]
    if trial and trial.name in TIMED:
        info=metadata(trial.name)
        timing=[f"TEMPORAL {s} {trial.name} {info['model']} {info['calibration']}" for s in seeds]
    assert sorted(x for x in lines if x.startswith('TEMPORAL '))==sorted(timing)
    offset=trial.offset if trial is not None else 0
    initial=START
    proof=[v for v in lines if v.startswith('EXTEND_START ')]
    if offset:
        from extension_source import parent
        stamp=digest(root.parent/'search45/wave1/choice.json')
        start,restored_lr=parent(root,trial,stamp)
        initial=digest(start)
        assert sorted(proof)==[f'EXTEND_START {trial.stem} {s} {c} {stamp}'
                               for s,c in zip(seeds,trial.catalogs,strict=True)]
    else:
        assert not proof
    assert not any('SOLVER_FAULT' in s or s.startswith(('JOINT_START ','FIVE_FAILURE ')) for s in lines)
    assert sum(s.startswith('FIVE_OFFICIAL ') for s in lines)==2
    assert sorted(s for s in lines if s.startswith('LIGHT_START '))==[
        f'LIGHT_START {arm} {seed} {53001+offset} 0.995 0.9 {entropy} 0.01' for seed in seeds]
    assert sorted(s for s in lines if s.startswith('PPO_REDUCTION '))==[
        f'PPO_REDUCTION {seed} loss rollout' for seed in seeds]
    cont=[s.split() for s in lines if s.startswith('CONTINUE ')]
    assert len(cont)==2 and all(Path(x[1])==start and x[2:4]==['next',str(53001+offset)] for x in cont)
    assert cont[0][5]==cont[1][5]
    if offset:
        assert float(cont[0][5])==restored_lr
    model=verified(log,53000+offset+updates,offset=offset)
    meta=checkpoint(model,offset+updates,entropy)
    audits=[s.split(' lr ')[0].split(' ',2) for s in lines if s.startswith('AUDIT ')]
    assert [int(x[1]) for x in audits]==list(range(32,ticks+1,32))
    assert all(literal_eval(x[2])[0]==0 for x in audits)
    end,=[literal_eval(s.split(' ',2)[2]) for s in lines if s.startswith(f'TRAIN_END {ticks} ')]
    assert end==literal_eval(audits[-1][2]) and end[0]==end[4]==0
    bank=load(root.parent/'validation8741/bank.pt')
    results=[audit_rank(root,arm,seed,rank,ticks,bank,smoke,trial=trial) for rank,seed in enumerate(seeds)]
    ranks,buckets,ledger=zip(*results,strict=True)
    bucket=np.sum(buckets,axis=0)
    data=totals(bucket)
    assert data['steps']==STEPS*updates and data['done']==end[1]
    simultaneous=end[3]+data['failed']-data['done']
    assert 0<=simultaneous<=data['safety']
    rows=np.concatenate(ledger)
    billed=summarize_bills(rows)
    for kind,label in [('any','failed'),('timeout','timeout'),('safety','safety')]:
        assert billed[kind]['events']==data[label]
    groups=progress(lines,'score' if scored else arm,updates)
    if not scored:
        assert not any(v.startswith(('SCORE_TREE ','SCORE_BUCKETS ','SCORE_END ')) for v in lines)
    if arm=='tree':
        assert sorted(s for s in lines if s.startswith('CAUSE_START '))==[
            f'CAUSE_START {seed} {SAFETY} safety' for seed in seeds]
        if scored:
            from score_split import SWEEP
            assert sorted(s for s in lines if s.startswith('SCORE_TREE '))==[
                f'SCORE_TREE {seed} {SWEEP} fan 8 leaves 32 period 1 coin {seed+820000}' for seed in seeds]
            assert not any(s.startswith(('LIGHT_TREE ','LIGHT_BUCKETS ')) for s in lines)
            for j,r in enumerate(ranks):
                q=r['forks']
                assert f"SCORE_END {j} {ticks} {q['events']} {q['copies']} {q['starts']+q['copies']}" in lines
        else:
            for seed in seeds:
                cfg=schedule(trial.name if trial else None)
                assert lines.count(f'LIGHT_TREE {seed} {banner(*cfg)} {seed+820000}')==1
        counts=[v['forks']['copies'] for v in ranks]
        cuts=[v['forks']['cuts'] for v in ranks]
        assert f'JOINT_COUNTS {ticks} {counts} {cuts}' in lines
        assert f'SPLIT_FINAL {ticks} {sum(counts)} {counts}' in lines
        if not smoke:
            key='SCORE_BUCKETS' if scored else 'LIGHT_BUCKETS'
            assert np.array_equal(bucket,np.sum(groups[key],axis=0))
    else:
        assert not any(s.startswith(('CAUSE_START ','SPLIT_FINAL ','LIGHT_TREE ')) for s in lines)
        if online:
            assert len(np.unique(rows[:,1]))==data['failed']
        else:
            assert billed['any']['root_ess']==data['failed']
    intervals=[]
    if not smoke:
        whole=np.array(groups['FIVE_WINDOW'])
        n,d,c,s,flag=whole.sum(0).T
        assert np.array_equal(bucket.sum(0),np.stack((n,d,d-c,s),1))
        assert (flag-c).sum()==simultaneous
        for j,part in enumerate(whole.reshape(-1,10,5,5)):
            u,b,k,s,f=map(int,part.sum((0,1)))
            subset=rows[rows[:,0]//(1000*N*32)==j]
            mass=summarize_bills(subset)
            assert mass['any']['events']==b-k and mass['safety']['events']==s
            intervals.append(dict(end=offset+1000*(j+1),steps=u,done=b,failed=b-k,safety=s,timeout=b-k-s,
                                  simultaneous=f-k,coefficients=mass,task_counts=part.sum(0).tolist()))
    result=dict(arm=arm,start=initial,updates=updates,model=meta,ranks=ranks,solver_faults=end[0],
                initial_lr=float(cont[0][5]),simultaneous=simultaneous,total=data,coefficients=billed,
                intervals=intervals,bucket=bucket.tolist(),twelfths=list(TWELFTHS),fields=list(BUCKET))
    if trial and trial.name in TUNED:
        result['period'],result['quota']=schedule(trial.name)
    if scored:
        from score_split import SWEEP,scales
        if trial.name in BLENDS:
            result.update(proposal_mix=BLENDS[trial.name][1],half_life_updates=300)
        if trial.name!='score':
            from score_split import rule
            divisor,damp=rule(trial.name)
            result.update(reset_divisor=divisor,divide_by_path=damp)
        result.update(twelfths=None,group_names=['branched','unbranched'],scale_sha=SWEEP,
                      score_scales=scales(),path_limit=32,period=1)
    if online:
        from online_starts import MEMORY
        from slot_prior import PRIORS,LONG_PRIORS
        from reset_schedule import SCHEDULE,record as mix_record
        from bounded_reset import LIMITS
        from risk_bands import BANDS,LONG_BANDS
        from joint_reset import ACROSS as JOINT,TASK_STRENGTH
        from nested_reset import TASK_MIX,floor
        from cause_tilt import TILTS
        from late_reset import LATE
        from reset_strata import STRATIFIED as STRATA,SHUFFLE,MATCHED_STRATA
        if trial.name in STRATA:
            result.update(proposal_mix=0. if trial.name=='strata' else .5,half_life_updates=300,
                          jitter='one per same-step stratum',shuffle_seed_offset=SHUFFLE,
                          order='task/type' if trial.name=='strata' else 'task/q_over_p')
        if trial.name in MATCHED_STRATA:
            result.update(matched_law=MATCHED_STRATA[trial.name])
        if trial.name in LATE:
            cutoff,mix,updates=LATE[trial.name]
            result.update(proposal_mix=mix,half_life_updates=updates,
                          cause_multipliers=[0.,1.,0.],exclude_through=cutoff)
        if trial.name in TILTS:
            result.update(proposal_mix=.5,half_life_updates=300,cause_multipliers=list(TILTS[trial.name]))
        if trial.name in JOINT:
            cost,pool=JOINT[trial.name]
            result.update(proposal_mix=TASK_STRENGTH.get(trial.name,.5),half_life_updates=300,
                          cost_exponent=cost,task_only=pool,joint_normalization=True)
        if trial.name in BANDS:
            strength,label=BANDS[trial.name]
            result.update(proposal_mix=.5,half_life_updates=300,
                          stratum_prior=32,slot_prior=strength,rank_by=label)
            if trial.name in SCHEDULE:
                result.update(proposal_mix=max(SCHEDULE[trial.name]),schedule=mix_record(trial.name,ranks))
            if trial.name in TASK_MIX:
                result.update(proposal_mix=1.-floor(trial.name),min_q_over_p=floor(trial.name),
                              task_mix=TASK_MIX[trial.name],within_task_mix=.5,task_rule='bytask')
            if trial.name in LIMITS:
                result.update(allocation='bounded proportional',min_q_over_p=.5,
                              max_q_over_p=LIMITS[trial.name])
            if trial.name in LONG_BANDS:
                result.update(half_life_updates=900,variance_factor=trial.name=='bandvar')
        if trial.name in ('latetask','lateband'):
            result.update(cause_multipliers=[0.,1.,0.],exclude_through=5)
            if trial.name=='latetask':
                result.update(proposal_mix=.75,half_life_updates=300,min_q_over_p=.25,
                              task_mix=.5,within_task_mix=.5,task_rule='bytask')
        if trial.name in PRIORS:
            group,temper,cost=PRIORS[trial.name]
            result.update(proposal_mix=.5,half_life_updates=300,
                          cell_prior=group,variance_factor=temper,cost_exponent=cost)
        if trial.name in LONG_PRIORS:
            group,temper,strength=LONG_PRIORS[trial.name]
            result.update(proposal_mix=.5,half_life_updates=900,cell_prior=group,
                          variance_factor=temper,slot_prior=strength,cost_exponent=.5)
        if trial.name in MEMORY:
            result['proposal_mix'],result['half_life_updates']=MEMORY[trial.name]
        # All histories have one unbranched path per reset and continuous weights.
        result.update(bucket=None,twelfths=None,by_task=bucket.sum(0).tolist())
    if trial is not None and arm=='control':
        from online_report import measures
        result['concentration']=measures(rows,ticks,N)
    return result


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))

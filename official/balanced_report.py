"""Balanced task quota comparison and reconciliation of every split suffix."""
from ast import literal_eval
import json
from pathlib import Path
import sys
import numpy as np
import torch
from dual_report import training
from draw_report import summarize as draw_summary
from five import TASKS
from matched import audit, compare, sha


def rate(counts):
    steps,completed,failed=map(int,counts)
    return dict(steps=steps,done=completed,failed=failed,
                raw10k=10000*failed/steps if steps else None,
                per_completion=failed/completed if completed else None)


def windows(log):
    """Can also be run on a prefix that has completed a 100-update window."""
    rows={}
    for line in log.read_text().splitlines():
        if not line.startswith(('RISK_WINDOW ','SPLIT_BUCKETS ')):
            continue
        key,t,data=line.split(' ',2)
        row=rows.setdefault(int(t),{})
        assert key not in row
        row[key]=literal_eval(data)
    groups=[]
    for t,r in sorted(rows.items()):
        if 'SPLIT_BUCKETS' not in r:
            continue
        assert t==3200*(len(groups)+1)
        x=np.asarray(r['SPLIT_BUCKETS'],dtype=np.int64)
        risk=r['RISK_WINDOW']
        assert x.shape==(3,5,3) and (x>=0).all() and (x[:,:,1:]<=x[:,:,:2]).all()
        assert x[:,:,0].sum()==8192*3200
        assert np.array_equal(x.sum(0),[[v['steps'],v['done'],v['failed']] for v in risk])
        w=np.array([.5,1.,2.])[:,None,None]
        weighted=(x*w).sum(0)
        assert np.array_equal(weighted[:,[0,2]],[[v['weighted_steps'],v['weighted_failed']] for v in risk])
        assert np.allclose((x*w*w).sum(0)[:,0],[v['weighted_steps']**2/v['step_ess'] for v in risk])
        groups.append(x)
    return np.array(groups)


def partition(x):
    return dict(branch=rate(x[0]),unit=rate(x[1]),survivor=rate(x[2]),
                nonbranch=rate(x[1:].sum(0)),all=rate(x.sum(0)))


def within_inspection(frac,task,ranks,ticks,s):
    # Compare tighter cutoffs among already chosen sources in the same
    # rank, task and boundary. Do not pool scores across policy versions.
    assert 0 < frac <= 1 and sum(ranks)==len(task)==len(ticks)==len(s)
    keep=np.zeros(len(task),dtype=bool)
    rank=np.repeat(np.arange(len(ranks)),ranks)
    group=(rank*1000+ticks//32)*5+task
    order=np.lexsort((-s,group))
    _,counts=np.unique(group,return_counts=True)
    offsets=np.repeat(counts.cumsum()-counts,counts)
    k=np.maximum(1,np.rint(frac*counts).astype(int))
    keep[order]=np.arange(len(group))-offsets<np.repeat(k,counts)
    assert keep.sum()==k.sum()
    return keep


def pairs(log, prefix, expected):
    buckets=windows(log)
    assert len(buckets)==10
    total=buckets.sum(0)
    lines=log.read_text().splitlines()
    end,=[s for s in lines if s.startswith('SPLIT_FINAL ')]
    _,cut,n,by_rank=end.split(' ',3)
    ranks=literal_eval(by_rank)
    assert int(cut)==32000 and len(ranks)==2 and min(ranks)>0 and sum(ranks)==int(n)==expected
    paths=[Path(f'{prefix}-{i}.pt') for i in range(2)]
    data=[torch.load(path,map_location='cpu',weights_only=True) for path in paths]
    for i,r in enumerate(data):
        assert r['rank']==i and r['ticks']==32000 and r['events'].shape==(ranks[i],8)
        assert r['end'].shape==(ranks[i],3)
    events=torch.cat([r['events'] for r in data]).numpy()
    raw=torch.cat([r['end'] for r in data]).numpy()
    assert np.isfinite(events).all() and np.array_equal(events[:,:5],events[:,:5].astype(int))
    ticks,task,age,dropped,keeper=events[:,:5].astype(np.int64).T
    s,low,keep=events[:,5:].T
    assert ((ticks>0)&(ticks<32000)&(ticks%32==0)).all()
    assert ((task>=0)&(task<5)).all() and (events[:,2:5]>0).all()
    assert (s>=low).all() and (s>=keep).all() and (events[:,5:]>=0).all() and (events[:,5:]<=1).all()
    closed=raw>0
    failed=raw%2==1
    stop=np.where(closed,raw//2,32000)
    steps=stop-ticks[:,None]
    ages=np.stack((age,age,keeper),axis=1)
    assert (steps>0).all() and (steps+ages<=350).all() and (stop<=32000).all()
    # Reconcile both censored and completed suffixes at every window boundary.
    for j in range(10):
        lo=3200*j
        hi=lo+3200
        duration=(np.minimum(hi,stop)-np.maximum(lo,ticks[:,None])).clip(min=0)
        done=closed & (stop>lo) & (stop<=hi)
        for b,cols in ((0,[0,1]),(2,[2])):
            recovered=np.stack([np.bincount(task,weights=v[:,cols].sum(1),minlength=5)
                                for v in (duration,done,done & failed)],1)
            assert np.array_equal(buckets[j,b],recovered)

    def summary(mask):
        if not mask.any():
            return None
        settled=mask & closed[:,:2].all(1)
        u,v = failed[settled,:2].T
        table=np.bincount(2*u.astype(int)+v,minlength=4).reshape(2,2)
        descendants=failed[mask,:2]
        d=closed[mask,:2]
        r=steps[mask,:2]
        return dict(events=int(mask.sum()),settled_pairs=int(settled.sum()),
                    src_fail_by_copy_fail=table.tolist(),
                    copy_failure_given_src_failure=float(v[u].mean()) if u.any() else None,
                    copy_failure_given_src_success=float(v[~u].mean()) if (~u).any() else None,
                    source_score_mean=float(s[mask].mean()),
                    source_score_p10_p50_p90_p99=np.percentile(s[mask],[10,50,90,99]).tolist(),
                    age_p10_p50_p90=np.percentile(age[mask],[10,50,90]).tolist(),
                    suffix=rate((r.sum(),d.sum(),descendants.sum())),
                    failures_by_lead={k:int((descendants & (r<=k)).sum()) for k in (5,10,20)})

    def top(frac):
        use=np.zeros(len(task),dtype=bool)
        for k in range(5):
            idx=np.flatnonzero(task==k)
            order=np.argsort(-s[idx],kind='stable')
            use[idx[order[:round(frac*len(idx))]]]=True
        return summary(use)

    def conditional(mask):
        # Limit eligibility using the split time alone. This preserves failures
        # whose sibling requires the full remaining episode to reach a result.
        valid=mask & (ticks+350-age<=32000)
        assert closed[valid,:2].all()
        def event(sel,k):
            n=int(sel.sum())
            if n==0:
                return dict(sources=0)
            y=failed[sel,1]
            t=steps[sel,1]
            return dict(sources=n,copy_failed=int(y.sum()),copy_failure_rate=float(y.mean()),
                        copy_failed_by_k=int((y & (t<=k)).sum()),
                        copy_failed_before_horizon=int((y & (t+age[sel]<350)).sum()),
                        copy_median_remaining=float(np.median(t)))
        out={'sources_with_full_followup':int(valid.sum())}
        for k in (5,10,20):
            near=valid & failed[:,0] & (steps[:,0]<=k)
            early=near & (steps[:,0]+age<350)
            out[k]=dict(within=event(near,k),exact=event(near & (steps[:,0]==k),k),
                        before_horizon=event(early,k),exact_before_horizon=event(early & (steps[:,0]==k),k),
                        horizon=event(near & ~early,k),
                        not_failed_by_k=event(valid & ~near,k))
        return out

    def score_profile(mask):
        # Count all sources with a full potential horizon, without conditioning
        # on observing early failures. Siblings are summarized separately.
        valid=mask & (ticks+350-age<=32000)
        assert closed[valid,:2].all()
        src=failed[valid,0]
        durations=steps[valid,0]
        limit=(age[valid]+durations)==350
        return dict(events=int(valid.sum()),source_failures=int(src.sum()),
                    failures_at_horizon=int((src & limit).sum()),source_steps=int(durations.sum()),
                    source_steps_until_failed=int(durations[src].sum()),
                    near={k:dict(failed=int((src & (durations<=k)).sum()),
                                 before_horizon=int((src & (durations<=k) & ~limit).sum()))
                          for k in (5,10,20)})

    out=dict(ranks=ranks,sidecar_sha=[sha(p) for p in paths],
             weights=partition(total.sum(1)),
             by_task={key:partition(total[:,j]) for j,key in enumerate(TASKS)},
             by_window=[partition(b.sum(1)) for b in buckets],
             all_pairs=summary(task>=0),near_failure=conditional(task>=0),
             score_profile={str(f):score_profile(within_inspection(f,task,ranks,ticks,s)) for f in (1.,.5,.1)},
             by_task_score_profile={key:score_profile(task==j) for j,key in enumerate(TASKS)},
             by_task_pairs={key:summary(task==j) for j,key in enumerate(TASKS)},
             by_age_pairs={f'{a}-{b-1}':summary((age>=a)&(age<b))
                           for a,b in ((1,11),(11,33),(33,101),(101,301),(301,350))},
             highest_score_within_task={str(f):top(f) for f in (.01,.1,.25,.5)},
             # Upstream randomizes the initial episode clock on the first batch.
             # Once-only sources and victims have never been overwritten, so their
             # actual prefix length is the smaller of wall ticks and episode age.
             dropped_prefix_steps=int(np.minimum(ticks,dropped).sum()),
             source_prefix_steps=int(np.minimum(ticks,age).sum()),
             initial_age_adjustment=dict(source=int((age-ticks).clip(min=0).sum()),
                                         dropped=int((dropped-ticks).clip(min=0).sum()),
                                         source_count=int((age>ticks).sum()),
                                         dropped_count=int((dropped>ticks).sum())))
    for j,name in enumerate(('source','copy','survivor')):
        out[name]=rate((steps[:,j].sum(),closed[:,j].sum(),failed[:,j].sum()))
    assert out['score_profile']['1.0']['events']==out['near_failure']['sources_with_full_followup']
    for k in (5,10,20):
        entry=out['score_profile']['1.0']['near'][k]
        assert entry['failed']==out['near_failure'][k]['within']['sources']
        assert entry['before_horizon']==out['near_failure'][k]['before_horizon']['sources']
    assert out['all_pairs']['suffix']==out['weights']['branch']
    assert out['survivor']==out['weights']['survivor']
    return out


def training_catalog(log):
    """Reset cell counts for each arm. Rank lines can arrive in either order."""
    counts=[]
    for line in log.read_text().splitlines():
        if not line.startswith('FIVE_BANK '):
            continue
        cells=np.asarray(literal_eval(line[line.index('[['):]),dtype=np.int64)
        assert cells.shape==(7,5) and cells.sum()==8192 and (cells>0).all()
        counts.append(cells)
    assert len(counts)==2
    total=sum(counts)
    return dict(tag_by_task=total.tolist(),by_task=total.sum(0).tolist(),
                total=int(total.sum()))


def account(control, method, split_audit=None):
    """Exact accounting at fixed step count. No untreated outcome is imputed."""
    a,b=control['all'],method['all']
    assert a['steps']==b['steps'] and min(a['done'],b['done'])>0
    d=b['failed']-a['failed']
    more_per_episode=b['done']*(b['failed']/b['done']-a['failed']/a['done'])
    volume=(b['done']-a['done'])*a['failed']/a['done']
    assert abs(d-more_per_episode-volume)<1e-6
    # Compare task rates using the method's step mix, keeping the step budget fixed.
    mix=within=0.
    for c,m in zip(control['tasks'],method['tasks'],strict=True):
        ref=c['failed']/c['steps']
        mix+=(m['steps']-c['steps'])*ref
        within+=m['failed']-m['steps']*ref
    assert abs(d-mix-within)<1e-6
    out=dict(raw_difference=d,change_in_completion_count=b['done']-a['done'],
             per_episode_at_method_volume=more_per_episode,volume_at_control_rate=volume,
             step_mix_at_control_task_rates=mix,within_task_at_method_mix=within,
             failure_draw_difference=b['failed_terminal_appearances']-a['failed_terminal_appearances'])
    if split_audit is None:
        return out
    branch=split_audit['weights']['branch']
    survivor=split_audit['weights']['survivor']
    # Raw minus weighted is exactly half the two branches less one survivor.
    for field in ('steps','failed'):
        assert .5*branch[field]-survivor[field]==b[field]-b['weighted_'+field]
    weight_gap=b['failed']-b['weighted_failed']
    budget_gap=(b['weighted_steps']-b['steps'])*a['failed']/a['steps']
    residual=b['weighted_failed']-b['weighted_steps']*a['failed']/a['steps']
    assert abs(d-weight_gap-budget_gap-residual)<1e-6
    joint=split_audit['all_pairs']['src_fail_by_copy_fail'][1][1]
    assert 2*joint<=branch['failed']
    out.update(raw_minus_weighted_failures=weight_gap,
               weighted_step_difference_at_control_rate=budget_gap,
               weighted_rate_residual=residual,
               pairs_both_failed=joint,failed_lineages_counting_siblings_once=b['failed']-joint)
    return out


def run(root, modes=('control','split')):
    assert modes[0]=='control'
    baseline=json.loads(Path(__file__).with_name('dualCheck53.json').read_text())
    start=Path(Path('stable.path').read_text().strip())
    prior,old=training(Path('dualStableA.log'),start,2)
    keys=['valid-53000','dualStableA-54000']
    names=['start','rj40']
    models=[start,prior]
    arms={}
    classifier=sha(root.parent/'rollouts/StableScale20.pt')
    assert classifier=='230fee1ad8efe25aafde77d7bcb50c07a7315bf86fe306480ab128cb5082b2f6'
    counts=None
    tree=None
    for mode in modes:
        stem='balancedStableA' if mode=='control' else mode+'BalancedStableA'
        log=Path(stem+'.log')
        lines=log.read_text().splitlines()
        assert sorted(s for s in lines if s.startswith('SAMPLER '))==[
            f'SAMPLER {seed} BalancedVariantScore 5 7' for seed in (66,67)]
        assert not any(s.startswith('TASK_SHARE ') for s in lines)
        assert len([s for s in lines if s.startswith('FIVE_OFFICIAL ')])==2
        assert sum(s.endswith(('CAP 0','CAP 0.0')) for s in lines)==2
        model,row=training(log,start,2,mode,details=True)
        assert row['initial_lr']==old['initial_lr']
        assert {v['sha'] for v in row['probes'].values()}=={classifier}
        assert all(.19 < t['done']/row['all']['done'] < .21 for t in row['tasks'])
        if mode=='split':
            counts=pairs(log,root.parent/'balanced20/pairs-1000',row['splits'])
            assert all(counts['weights']['all'][k]==row['all'][k] for k in ('steps','done','failed'))
        elif mode=='tree':
            from tree_report import check
            tree=check(log,root.parent/'balanced20/tree-1000')
            assert tree['counts']['copies']==row['splits']
            assert all(tree['weights']['all'][k]==row['all'][k] for k in ('steps','done','failed'))
        else:
            assert not any(s.startswith(('SPLIT_BUCKETS ','TREE_BUCKETS ','SPLIT_FINAL ')) for s in lines)
        models.append(model)
        names.append(mode)
        keys.append(stem+'-54000')
        row['training_catalog']=training_catalog(log)
        row['draw_summary']=draw_summary(log,row,mode)
        arms[mode]=row
    bank,stats,results,slots=audit(root,models,keys)
    assert bank==baseline['bank'] and all(stats[k]==baseline['stats'][k] for k in keys[:2])
    diffs={name+'_minus_'+names[j]:compare(results[j],results[i],slots)
           for i,name in enumerate(names) for j in range(i)}
    assert diffs['rj40_minus_start']==baseline['pairs']['dual_minus_start']
    accounting={k:account(arms['control'],v,counts if k=='split' else None)
                for k,v in arms.items() if k!='control'}
    return dict(bank=bank,stats=stats,pairs=diffs,training=arms,split_audit=counts,accounting=accounting,
                **({'tree_audit':tree} if tree is not None else {}),
                rj40_training_catalog=training_catalog(Path('dualStableA.log')),
                control_minus_rj40=account(old,arms['control']))


if __name__=='__main__':
    modes=tuple(sys.argv[2:]) or ('control','split')
    print(json.dumps(run(Path(sys.argv[1]),modes),indent=2,allow_nan=False))

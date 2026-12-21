"""Reconcile the proposal, branching, interrupted lanes and actual PPO coverage."""
from ast import literal_eval
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
from coverage_report import check as coverage
from safety_support import audit as safety_support
from draw_report import summarize
from failure_mass import combine
from matched import sha
from state_risk import load
from target_report import exposure
from tree_report import group,rank_check
from window_report import report as windows


def at_cut(log,ticks):
    """Read only completed audit windows through the selected checkpoint."""
    lines=log.read_text().splitlines()
    filtered=[]
    for s in lines:
        if s.startswith(('AUDIT ','RISK_WINDOW ','RISK_SUPPORT ','FIVE_WINDOW ','TREE_BUCKETS ',
                         'RISK_TRACE ','RISK_DRAWS ','JOINT_COUNTS ','SPLIT_FINAL ')):
            t=int(s.split()[1])
            if t>ticks:
                continue
        filtered.append(s)
    return filtered,SimpleNamespace(read_text=lambda:'\n'.join(filtered))


def first_rollout(lines,done,success,rows,reduction):
    """Both runs use the same start model. They need not collect identical first rollouts."""
    trace,=[literal_eval(s.split(' ',2)[2])[0] for s in lines if s.startswith('RISK_TRACE 3200 ')]
    first=np.concatenate([x[x[:,0]<4096*32] for x in rows])
    assert len(rows)==2 and len(first)==trace[0]
    assert (first[:,3]==1).all()  # timeout is impossible by tick 32
    hits=np.ones(len(first)) if reduction=='loss' else first[:,6]
    assert hits.sum()*5==trace[1] and (hits>0).sum()==trace[2]
    simultaneous=int(len(first)+success-done)
    assert 0<=simultaneous<=min(success,len(first))
    return dict(steps=8192*32,done=int(done),safety=len(first),success_flag=int(success),
                simultaneous=simultaneous,used=int(trace[2]),appearances=int(hits.sum()))


def check_draws(lines,rows,updates,reduction,coverage):
    """Reconcile each PPO trace and sum one-rollout expectations given its input."""
    traces=[(int(s.split()[1]),literal_eval(s.split(' ',2)[2]))
            for s in lines if s.startswith('RISK_TRACE ')]
    assert [t for t,_ in traces]==list(range(3200,updates*32+1,3200))
    trace=np.array([a for _,a in traces])
    assert trace.shape==(updates//100,100,4)
    trace=trace.reshape(updates,4)
    data=np.concatenate(rows)
    index=(data[:,0]//(4096*32)).astype(np.int64)
    assert ((index>=0)&(index<updates)).all() and reduction in ('loss','draw')
    normalized=data[:,5]
    draws=data[:,6]
    ones=np.ones(len(data))
    used,expected=(ones,ones) if reduction=='loss' else (draws,normalized)
    def per_update(x):
        return np.bincount(index,weights=x,minlength=updates)
    assert np.array_equal(per_update(ones),trace[:,0])
    assert np.array_equal(per_update(used)*5,trace[:,1])
    assert np.array_equal(per_update(used>0),trace[:,2])
    np.testing.assert_allclose(per_update(expected),trace[:,3],rtol=1e-10,atol=1e-10)
    # A random offset on a unit grid hits an interval of length a with
    # probability min(1, a). Selection events for different rows can depend
    # on each other. Only linearity of expectation is required here.
    for key,mask in [('any',index>=0),('safety',data[:,3]==1),('timeout',data[:,3]==0)]:
        v=coverage[key]
        a=normalized[mask]
        m=draws[mask]
        assert len(a)==v['raw'] and (m>0).sum()==v['draw_hits'] and m.sum()==v['draw_total']
        np.testing.assert_allclose(a.sum(),v['normalized_mass'],rtol=1e-10)
        v['expected_distinct_draw']=float(np.minimum(a,1.).sum())
    np.testing.assert_allclose(coverage['any']['expected_distinct_draw'],
                               sum(coverage[k]['expected_distinct_draw'] for k in ('safety','timeout')))


def forest(folder,planned,ticks,seeds,lines,ledger,training):
    a,=[s for s in lines if s.startswith(f'JOINT_COUNTS {ticks} ')]
    left,right=a.split(' ',2)[2].split('] [')
    copies=literal_eval(left+']')
    cuts=literal_eval('['+right)
    assert len(copies)==len(cuts)==2
    if planned*32==ticks:
        assert f'SPLIT_FINAL {ticks} {sum(copies)} {copies}' in lines
    records=[]
    rebuilt=0
    for rank,seed in enumerate(seeds):
        record=load(folder/f'tree-{seed}.pt')
        ratios=(record['p']/record['q']).float().double().numpy()
        path=folder/f'tree-{planned}-{rank}.pt'
        b,r=rank_check(path,rank,ticks,period=8,ratios=ratios)
        assert r['copies']==copies[rank] and r['joint']['cuts']==cuts[rank]
        assert 0<cuts[rank]<copies[rank]
        rebuilt=rebuilt+b
        records.append(r)
    vals=[a['joint'] for a in records]
    masses={k:combine([d['failure_weights'][k] for d in vals]) for k in ('any','safety','timeout')}
    ledger['failure_weights']=masses
    assert masses['any']['events']==ledger['all']['failed']
    assert masses['safety']['events']==ledger['all']['safety']
    assert masses['any']['slots']==ledger['all']['failed_slots']
    keys=('copies','events','roots','repeat_events','dropped_prefix_steps','failed_roots',
          'multiple_failure_roots','failed_leaves')
    counts={k:sum(d[k] for d in records) for k in keys}
    assert masses['any']['roots']==masses['any']['events']-counts['failed_leaves']+counts['failed_roots']
    counts['cuts']=sum(cuts)
    for k in ('actual_fan','requested_fan'):
        counts[k]={i:sum(r[k][i] for r in records) for i in (2,4,8)}
    causes=[r['causes']['all'] for r in records]
    counts['branch_causes']={k:sum(q[k] for q in causes) for k in causes[0]}
    assert counts['events']==counts['roots']+counts['repeat_events']
    out=dict(counts=counts,digests=[r['digest'] for r in records])
    if training is not None:
        for k,j in [('steps_by_task','weighted_steps'),('failures_by_task','weighted_failed')]:
            np.testing.assert_allclose(np.sum([v[k] for v in vals],axis=0),
                                       [t[j] for t in training['tasks']],rtol=1e-10)
        sq=sum(sum(v['squares_by_task']) for v in vals)
        train=training['all']
        assert train['steps']==8192*ticks and train['done']==ledger['draw']['total']-8192
        assert training['splits']==sum(copies)
        np.testing.assert_allclose(sq,train['weighted_steps']**2/(train['relative_step_ess']*train['steps']),
                                   rtol=1e-9)
        z=[s.split(' ',2)[1:] for s in lines if s.startswith('TREE_BUCKETS ')]
        assert [int(t) for t,_ in z]==list(range(3200,ticks+1,3200))
        actual=np.array([literal_eval(v) for _,v in z],dtype=np.int64)
        assert actual.shape==rebuilt.shape and (actual>=0).all()
        assert np.array_equal(actual[:,:4],rebuilt[:,:4]) and np.array_equal(actual[:,5],rebuilt[:,5])
        assert not rebuilt[:,4].any()
        assert np.array_equal(np.sum([r['ordinary_slots_by_task'] for r in records],axis=0),actual[:,4].sum(0))
        for i,w in enumerate(training['windows']):
            assert actual[i].sum((0,1)).tolist()==[w[k] for k in ('steps','done','failed')]
        out['by_multiplier']=group(actual.sum((0,2)))
    return out,[v['steps_by_slot'] for v in vals]


def analyze(log,root,planned,updates,reduction,*,penalty=False):
    assert (planned,updates) in ((36,36),(1000,1000),(2000,1000),(2000,2000))
    assert reduction in ('loss','draw')
    ticks=updates*32
    folder=root/'half' if planned>updates else root
    seeds=(966,967) if planned==36 else (66,67)
    lines,view=at_cut(log,ticks)
    model,=[Path(x.split()[1]) for x in lines if x.startswith('VERIFIED ') and int(x.split()[2])==ticks]
    assert model.name==f'model_{53000+updates}.pt'
    start=Path(Path('stable.path').read_text().strip())
    cont=[s.split() for s in lines if s.startswith('CONTINUE ')]
    assert len(cont)==2 and all(Path(s[1])==start and s[2:4]==['next','53001'] for s in cont)
    assert cont[0][5]==cont[1][5]
    marker='FIVE_FAILURE ' if penalty else 'FIVE_OFFICIAL '
    assert sum(s.startswith(marker) for s in lines)==2
    assert sum(s.endswith(('CAP 0','CAP 0.0')) for s in lines)==2
    assert not any(s.startswith('TASK_SHARE ') for s in lines)
    score=sha(root.parents[1]/'rollouts/StableEqual20.pt')
    assert score=='426e2dbb4927af0f1f3024757a50d9baf0def03afa06d49e68872fe370099ea2'
    history=[s.split(' lr ')[0].split(' ',2) for s in lines if s.startswith('AUDIT ')]
    assert [int(s[1]) for s in history]==list(range(32,ticks+1,32))
    limits=np.array([literal_eval(s[2]) for s in history])
    assert limits.shape==(updates,5) and not limits[:,[0,4]].any()
    if planned==updates:
        final,=[s for s in lines if s.startswith('TRAIN_END ')]
        assert int(final.split()[1])==ticks and literal_eval(final.split(' ',2)[2])==limits[-1].tolist()
    result=dict(planned=planned,updates=updates,reduction=reduction,score=score,model=sha(model),start=sha(start),
                initial_lr=float(cont[0][5]),solver_faults=0,steps=ticks*8192)
    row=None
    if updates>=1000:
        row=windows(view,'tree',details=True,joint_updates=updates)
        assert {r['sha'] for r in row['probes'].values()}=={sha(root.parents[1]/'rollouts/StableScale20.pt')}
        row['draw_summary']=summarize(view,row,'tree',updates=updates)
        result['training']=row
    e=exposure(root,'tree',row,ticks,seeds,joint_folder=folder,plan_updates=planned)
    assert e['draw']['total']==limits[-1,1]+8192
    for seed,r in zip(seeds,e['ranks'],strict=True):
        assert f'CAUSE_START {seed} {score} safety' in lines
        assert f'PPO_REDUCTION {seed} {reduction} rollout' in lines
        assert any(s.startswith('JOINT_START '+str(seed)+' '+r['proposal']['sha']+' ') for s in lines)
        assert any(s.startswith(f"TARGET_START tree {seed} {r['bank']} {r['initial']} ") and
                   s.endswith(' age_zero') for s in lines)
        assert any(s.startswith(f"TARGET_END tree {seed} {ticks} {r['draw']['total']} ") for s in lines)
        assert any(s.startswith(f'PPO_COVERAGE coverage-tree-{seed}.pt {ticks} ') for s in lines)
        ref=root.with_name('checkA' if planned==36 else 'runA')
        if penalty:
            ref=root.with_name('failureCheckControl' if planned==36 else 'failureControl')
        for key in ('catalog','control'):
            f=f'{key}-{seed}.pt'
            assert sha(root/f)==sha(ref/f)
    result['forest'],step_mass=forest(folder,planned,ticks,seeds,lines,e,row)
    e['coverage']=coverage(folder,'tree',seeds,ticks,reduction=='loss',e,row,
                           control=root if ticks<=32000 else None)
    support,lineage,tasks=safety_support(root,folder,seeds,ticks,e,step_mass)
    e.update(safety_support=support,safety_by_lineage=lineage,safety_by_task=tasks)
    if row is not None:
        for values,ref in zip(tasks,row['tasks'],strict=True):
            for k in ('steps','weighted_steps','completed'):
                v=sum(g[k] for g in values.values())
                np.testing.assert_allclose(v,ref['done' if k=='completed' else k],rtol=1e-10)
        rows=[load(folder/f'coverage-tree-{s}.pt')['rows'].numpy() for s in seeds]
        check_draws(lines,rows,updates,reduction,e['coverage'])
        result['first_rollout']=first_rollout(lines,limits[0,1],limits[0,3],rows,reduction)
        total_weight=sum(k['weighted_steps'] for k in e['safety_support'].values())
        np.testing.assert_allclose(total_weight,row['all']['weighted_steps'],rtol=1e-10)
    result['exposure']=e
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    out=analyze(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
    print(json.dumps(out,indent=2,allow_nan=False))

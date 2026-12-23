"""Verify both ranks, the reference classifier, PPO exposure, and checkpoint closure."""
from ast import literal_eval
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from global_replay import replay
from joint_compare import verified
from light_report import checkpoint,progress,STEPS
from pool_catalog import check,location,score_table,SEEDS,SIZE,WIDTH,REFERENCE
from pool_runtime import BANK,average,predictions
from search_training import traces
from search_trial import Trial,SAFETY
from five_banks import OFFICIAL as START
from pool_schedule import OPEN
from state_risk import digest,load
from target_training import fingerprint
from temporal_rank import metadata,validate


def reference(root,bank):
    folder=location(root)
    path=folder/'reference.pt'
    d=load(path)
    assert d['model']==SAFETY and d['bank']==BANK
    base=root/'rollouts'/'StableScale20.pt'
    assert digest(base)==REFERENCE
    summary=load(base)['summary']
    errors=[]
    for j,s in enumerate(SEEDS):
        f=folder/f'inputs-{s}.pt'
        assert digest(f)==d['parts'][j]
        z=load(f)
        assert z['seed']==s and z['bank']==BANK and z['model']==SAFETY
        x=predictions(z['features'],base.with_name('StableEqual20.pt'),summary)
        torch.testing.assert_close(x,z['prediction'],rtol=1.e-5,atol=1.e-6)
        assert torch.equal(z['prediction'],d['predictions'][j])
        errors.append(float((x-z['prediction']).abs().max()))
        del z
    risk=average(*d['predictions'])
    assert torch.equal(d['scores'],risk)
    cells=bank['cells']
    p,q=score_table(cells,risk)
    tasks=cells%5
    w=p/q
    score=[float(risk[tasks==i].mean()) for i in range(5)]
    info=dict(bank=BANK,sha=digest(path),model=SAFETY,mean_score=score,recomputed_error=errors,
              inputs=d['parts'],table=fingerprint([p,q]),size=SIZE,
              q=np.bincount(tasks,weights=q).tolist(),min_ratio=float(w.min()),max_ratio=float(w.max()),
              expected_reset_ess=float(1/(q*w.square()).sum()))
    return info,risk.numpy()


def read_rank(trial,rank,folder,bank,ref,risk,lines,trace,series=None,*,resume=None):
    seed=trial.seeds[rank]
    ticks=trial.updates*32
    mode=trial.arm
    raw=folder/f'{mode}-{seed}.pt'
    log=folder/f'pool-{seed}.pt'
    coverage=folder/f'coverage-{mode}-{seed}.pt'
    rec=load(raw)
    assert rec['seed']==seed and rec['ticks']==ticks and rec['mode']==mode
    assert rec['material']==bank['materials'][rank]['material'] and rec['bank']==BANK
    assert rec['max_score_change']<=1.e-4 and rec['support_changes']==0
    expected=dict(reference=ref['sha'],model=SAFETY,global_mass=.5)
    cause=SAFETY
    if resume is not None:
        assert series is not None
        if trial.name.startswith('finish'):
            from finish_lock import spec,source
            assert spec(trial.name,trial.updates)==(trial.stem,mode)
            assert resume['source']==source(trial.name) and resume['mode']==mode
            assert not series['ends'] and resume['table']==ref['table'] and resume['age']==64000
            assert resume['uniform']==trial.name.endswith('a')
            if resume['uniform']:
                assert mode=='control' and resume['donor_table']==ref['donor_table']!=ref['table']
                assert ref['global_mass']==0.
                expected['global_mass']=0.
            else:
                assert resume['donor_table']==ref['table'] and ref['global_mass']==.5
        elif trial.name in ('matchclose','matchopen'):
            assert mode=='control' and not series['ends'] and resume['table']==ref['table']
            assert resume['donor_table']==ref['donor_table']!=ref['table'] and ref['global_mass']==0.
            expected['global_mass']=0.
        else:
            assert trial.name in ('growplain','growtree','lagclose')
            if trial.name=='lagclose':
                assert mode=='control' and not series['ends'] and resume['table']==ref['table']
        expected.update(model=resume['model'],risk=resume['risk'])
        cause=resume['risk']
    if series is not None and 'history' in series:
        expected.update(method=trial.name,split_divisor=series['quota'])
        if trial.name=='flatplain':
            expected['global_mass']=0.
    assert rec['proposal']==expected
    assert torch.equal(rec['slots']['cells'],bank['cells'])
    assert list(rec['slots']['tags'])==list(bank['info']['tags'])
    assert lines.count(f"POOL_START {seed} {ref['sha']} {rec['material']} {ref['table']}")==1
    assert lines.count(f"TARGET_START {mode} {seed} {BANK} {rec['initial']} {rec['max_score_change']} 0 age_zero")==1
    saved=dict(seed=seed,record=digest(raw),tape=digest(log),coverage=digest(coverage),
               material=rec['material'],initial=rec['initial'],error=rec['max_score_change'],
               draws=rec['draw_summary']['draws'],weighted_draws=rec['draw_summary']['weighted_draws'],
               batch0=fingerprint([rec['first']]),stream=fingerprint([rec['draw_summary']['uniforms'][:WIDTH]]))
    forks=None
    if mode=='tree':
        tree=folder/f'tree-{trial.updates}-{rank}.pt'
        forks=load(tree)
        assert forks['rank']==rank and forks['ticks']==ticks
        meta=metadata('softtime')
        assert lines.count(f"TEMPORAL {seed} softtime {meta['model']} {meta['calibration']}")==1
        assert lines.count(f"CAUSE_START {seed} {cause} safety")==1
        rows=forks['rows'].numpy()
        saved.update(tree=digest(tree),timing=validate('softtime',rows,forks['temporal']))
        for u,v in trace.items():
            prefix=rows[(rows[:,0]<32*u)&(rows[:,0]%32!=0)]
            assert len(prefix)==v[2] and int(prefix[:,7].sum())==v[3]
    data=replay(rec,load(log),load(coverage),forks,risk,None if series is None else dict(series,seed=seed))
    if series is not None:
        saved['versions']=series['offsets'][rank]
        saved['stage_draws']=rec['draw_summary']['per_version'].sum(1).tolist()
    saved.update(data)
    return saved


def schedule(lines,n,seeds=SEEDS):
    from pool_schedule import PARENT_LR
    assert len(seeds)==2 and seeds[1]==seeds[0]+1
    expected={36:24,5000:4000}[n]
    assert expected==OPEN[n]
    rates=[]
    for seed in seeds:
        parent=f'POOL_PARENT {seed} {START} 54000 1080020 8650883072 {PARENT_LR}'
        assert lines.count(parent)==1
        rows=[v.split() for v in lines if v.startswith(f'POOL_UPDATE {seed} ')]
        assert [int(x[2]) for x in rows]==list(range(1,n+1))
        assert [float(x[3]) for x in rows]==[.006]*expected+[0.]*(n-expected)
        rates.append(np.array([float(x[4]) for x in rows]))
    assert np.array_equal(*rates)
    a=rates[0]
    assert np.all(np.isfinite(a)) and a.min()>=9.9999997e-6 and a.max()<=.010001
    start=[float(x.rsplit(' lr ',1)[-1]) for x in lines if x.startswith('AUDIT ')]
    assert start==[PARENT_LR]+a[:-1].tolist()
    periods=[]
    for offset in range(0,n,1000):
        r=a[offset:offset+1000]
        periods.append(dict(at=54000+offset+len(r),median=float(np.median(r)),
                            floor=int((r<=1.0000000656873453e-5).sum()),last=float(r[-1])))
    return dict(open=expected,closed=n-expected,change_before=54001+expected,lr=periods)


def run(root,trial):
    from pool_schedule import PARENT_LR
    bank=check(root,BANK)
    ref,risk=reference(root,bank)
    log=Path(trial.stem+'.log')
    lines=log.read_text(errors='strict').splitlines()
    ticks=trial.updates*32
    assert not any('SOLVER_FAULT' in s or s.startswith(('Traceback','RuntimeError','FIVE_FAILURE ')) for s in lines)
    assert sum(s.startswith('FIVE_OFFICIAL ') for s in lines)==2
    start=Path(Path('base63.path').read_text().strip())
    assert digest(start)==START
    cont=[s.split() for s in lines if s.startswith('CONTINUE ')]
    assert len(cont)==2 and all(Path(v[1])==start and v[2:4]==['next','54001'] for v in cont)
    assert cont[0][5]==cont[1][5] and float(cont[0][5])==PARENT_LR
    plan=schedule(lines,trial.updates,trial.seeds)
    for s in trial.seeds:
        for tag in (f'POOL_TABLE {s} {BANK} {SIZE}',f'PPO_REDUCTION {s} loss rollout',
                    f'LIGHT_START {trial.arm} {s} 54001 0.995 0.9 0.006 0.01'):
            assert lines.count(tag)==1,tag
    last=verified(log,54000+trial.updates,offset=1000)
    model=checkpoint(last,trial.updates+1000,.006)
    assert load(last)['optimizer_state_dict']['param_groups'][0]['lr']==plan['lr'][-1]['last']
    audits=[s.split(' lr ')[0].split(' ',2) for s in lines if s.startswith('AUDIT ')]
    assert [int(x[1]) for x in audits]==list(range(32,ticks+1,32))
    assert all(literal_eval(x[2])[0]==0 for x in audits)
    end,=[literal_eval(s.split(' ',2)[2]) for s in lines if s.startswith(f'TRAIN_END {ticks} ')]
    assert end==literal_eval(audits[-1][2]) and end[0]==end[4]==0
    # Reuse common traces for softtime forks, while retaining the arm-specific logged stem.
    series,points=traces(SimpleNamespace(name=('softtime' if trial.arm=='tree' else 'ordinary'),
                                        stem=trial.stem,seeds=trial.seeds,entropy=.006,updates=trial.updates),lines)
    folder=trial.folder(root/'target20')
    path_check=changes=None
    if trial.name in ('flowplain','flowtree'):
        from flow_proof import verify
        path_check,changes=verify(root,trial,lines,bank,ref)
    history=None
    if trial.name in ('histplain','histtree','histlight','flatplain'):
        from catalog_proof import verify as prove
        if trial.name=='flatplain':
            risk=np.ones_like(risk)
        p,q=score_table(bank['cells'],torch.from_numpy(risk))
        tasks=bank['cells'].numpy()%5
        if trial.name=='flatplain':
            assert (q==1./SIZE).all()
            ref.update(table=fingerprint([p,q]),q=np.bincount(tasks,weights=q.numpy()).tolist(),
                       min_ratio=float((p/q).min()),max_ratio=float((p/q).max()),
                       expected_reset_ess=float(1/(p*p/q).sum()))
        path_check,history=prove(trial,lines,folder,risk,tasks,q.numpy())
    ranks=[read_rank(trial,j,folder,bank,ref,risk,lines,series[s],path_check) for j,s in enumerate(trial.seeds)]
    count=np.sum([r['by_task'] for r in ranks],axis=0)
    w=np.sum([r['weighted_by_task'] for r in ranks],axis=0)
    n,d,f,b=map(int,count.sum(0))
    assert n==trial.updates*STEPS and d==end[1] and 0<=end[3]+f-d<=b<=f
    if trial.arm=='tree':
        copies=[r['branches']['copies'] for r in ranks]
        cuts=[series[s][points[-1]][3] for s in trial.seeds]
        assert f'JOINT_COUNTS {ticks} {copies} {cuts}' in lines
        assert f'SPLIT_FINAL {ticks} {sum(copies)} {copies}' in lines
        for j,r in enumerate(ranks):
            assert sum(row[-1] for row in r['branches']['by_task'])==cuts[j]
            assert r['branches']['cross_task']>0
    else:
        assert not any(s.startswith(('SPLIT_FINAL ','TEMPORAL ','LIGHT_TREE ')) for s in lines)
    groups=progress(lines,'control',trial.updates)
    if trial.updates==5000:
        a=np.sum(groups['FIVE_WINDOW'],axis=0)
        assert np.array_equal(count,np.column_stack((a[:,0],a[:,1],a[:,1]-a[:,2],a[:,3])))
        for key,k in [('weighted_steps',0),('weighted_failed',2)]:
            logged=np.sum([[item[key] for item in row] for row in groups['RISK_WINDOW']],axis=0)
            np.testing.assert_allclose(w[:,k],logged,rtol=1.e-9,atol=1.e-8)
    totals=dict(steps=n,completed=d,failed=f,safety=b,timeout=f-b,raw_per_10k=f*10000/n,
                unique_failed_starts=sum(r['unique_failed_starts'] for r in ranks),
                by_task=count.tolist(),weighted_by_task=w.tolist(),
                draws=np.sum([r['draws'] for r in ranks],axis=0).tolist())
    return dict(stem=trial.stem,updates=trial.updates,start=START,arm=trial.arm,log=digest(log),
                entropy=trial.entropy,schedule=plan,initial_lr=float(cont[0][5]),solver_faults=end[0],model=model,
                reference=ref,total=totals,ranks=ranks,**({'refresh':changes} if changes else {}),
                **({'history':history} if history else {}),training=[series[s][points[-1]] for s in trial.seeds])

def pair(root,updates,flow=False):
    proof=[]
    records=[]
    parts=[]
    for name in (('flowplain','flowtree') if flow else ('poolplain','pooltree')):
        trial=Trial(name,66,updates)
        p=Path(trial.stem+'.json')
        a=json.loads(p.read_bytes())
        assert a['stem']==trial.stem and a['log']==digest(Path(trial.stem+'.log'))
        assert a['model']==checkpoint(verified(Path(trial.stem+'.log'),54000+updates,offset=1000),updates+1000,.006)
        proof.append(digest(p))
        records.append(a)
        parts.append(trial.folder(root/'target20'))
    left,right=records
    for k in ('updates','reference','start','entropy','solver_faults','initial_lr'):
        assert left[k]==right[k]
    for k in ('open','closed','change_before'):
        assert left['schedule'][k]==right['schedule'][k]
    common=[]
    early=[]
    for j,s in enumerate(SEEDS):
        a,b=left['ranks'][j],right['ranks'][j]
        for k in ('seed','material','initial','batch0','stream'):
            assert a[k]==b[k]
        x,y=[path/f'{r["arm"]}-{s}.pt' for path,r in zip(parts,records,strict=True)]
        assert digest(x)==a['record'] and digest(y)==b['record']
        u,v=load(x),load(y)
        for k in ('first','p','q'):
            assert torch.equal(u[k],v[k])
        m=min(len(u['draw_summary']['uniforms']),len(v['draw_summary']['uniforms']))
        matched=min(a['versions'][0],b['versions'][0]) if flow else m
        assert 0<matched<=m
        early.append(matched)
        for key,k in [('uniforms',m),('resets',matched)]:
            ux,vy=[z['draw_summary'][key][:k] for z in (u,v)]
            assert torch.equal(ux,vy) if key=='uniforms' else torch.equal(ux[:,1],vy[:,1])
        common.append(m)
    assert left['model']['sha']!=right['model']['sha']
    return dict(updates=updates,records=proof,shared_uniforms=common,reference=left['reference'],
                steps=updates*STEPS,control=left['total'],tree=right['total'],
                **({'common_before_update':early} if flow else {}))


if __name__=='__main__':
    torch.set_num_threads(4)
    assert len(sys.argv)==4 and sys.argv[2] in ('poolplain','pooltree','pair','flowplain','flowtree','flowpair',
                                                   'histplain','histtree','histlight','flatplain')
    root=Path(sys.argv[1])
    n=int(sys.argv[3])
    out=(pair(root,n,sys.argv[2]=='flowpair') if sys.argv[2] in ('pair','flowpair')
         else run(root,Trial(sys.argv[2],66,n)))
    print(json.dumps(out,allow_nan=False,indent=2))

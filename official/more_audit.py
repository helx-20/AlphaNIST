"""Independent replay of each extension, both classifier updates and the original first law."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch

from flow_proof import verify
from global_audit import reference,read_rank
from grow_source import PARENTS,check_law,parent_risk
from more_state import BANK,SEEDS,UPDATES,PILOT,trace,cut,verified
from light_report import checkpoint,progress,STEPS
from pool_catalog import check,score_table
from search_training import traces
from search_trial import Trial
from state_risk import digest,load
from target_training import fingerprint


def check_runtime():
    import more_plan,grow_source,search_trial
    assert PARENTS is more_plan.PARENTS is grow_source.PARENTS is search_trial.PARENTS, (
        'Rebuild the 64k snapshot and use the separate audit directory described in MORE_CN.md')
    import flow_fit,flow_hook,flow_paths,pool_runtime
    folder=Path(more_plan.__file__).resolve().parent
    modules=(grow_source,search_trial,flow_fit,flow_hook,flow_paths,pool_runtime)
    assert all(Path(m.__file__).resolve().parent==folder for m in modules)
    assert digest(folder/'finishParents65.json')=='142f514cdca01d3271ee1d67a32085c57eccc8f361c3a692895a54365c076654'
    assert digest(folder/'flow_fit.py')=='0b3b37b37f449ea14951a8e471b75354e9b48e64e343524e4088ee60da358513'
    assert [v.at for v in flow_paths.schedule(UPDATES)]==[64000,128000]
    assert Trial('growplain',70,UPDATES).seeds==SEEDS


check_runtime()


def first_draws(record,entry):
    d=record['draw_summary']
    p=record['p']
    q=d['versions'][0]
    check_law(entry,p,q,(p/q).float())
    u=d['uniforms'][:4096]
    cdf=q.cumsum(0)
    cdf[-1]=1.
    ids=torch.searchsorted(cdf,u,right=True)
    assert torch.equal(ids,record['first']) and torch.equal(q,record['q'])
    assert torch.equal(d['resets'][:4096,1],ids)
    return [fingerprint([v]) for v in (u,ids,(p/q).float()[ids])]


def run(root,name,n):
    entry=PARENTS[name]
    tr=Trial(name,70,n)
    age=64000+n
    log=Path(tr.stem+'.log')
    pilot=None
    if n==UPDATES:
        path=Path(Trial(name,70,PILOT).stem+'.json')
        pilot=json.loads(path.read_bytes())
        assert pilot['log']==digest(path.with_suffix('.log'))
    raw=log.read_bytes()
    data=trace(cut(raw,age),name,age,pilot)
    lines=raw.decode().splitlines()
    assert not any(s.startswith(('SOLVER_FAULT','Traceback','RuntimeError','AssertionError')) for s in lines)
    start,other=[Path(s.split()[1]) for s in lines if s.startswith('CONTINUE ')]
    assert start==other and digest(start)==entry['actor']
    assert checkpoint(start,11000,.006)['optimizer_steps']==1280020
    end=verified(log,age)
    model=checkpoint(end,age-53000,.006)
    opt=load(end)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[data['lr']]
    assert all(torch.isfinite(t).all() for v in opt['state'].values() for t in v.values() if torch.is_tensor(t))
    bank=check(root,BANK)
    ref,_=reference(root,bank)
    origin=parent_risk(root,name,ref['sha'])
    risk=origin['scores']
    p,q=score_table(bank['cells'],risk)
    check_law(name,p,q,(p/q).float())
    task=bank['cells']%5
    ref.update(model=entry['model'],risk=entry['risk'],table=entry['table'],ratio=entry['ratio'],
               mean_score=[float(risk[task==t].mean()) for t in range(5)],
               q=np.bincount(task.numpy(),weights=q.numpy()).tolist(),min_ratio=float((p/q).min()),
               max_ratio=float((p/q).max()),expected_reset_ess=float(1/(p*p/q).sum()))
    series,points=traces(SimpleNamespace(name='softtime' if tr.arm=='tree' else 'ordinary',
                        stem=tr.stem,seeds=SEEDS,entropy=.006,updates=n),lines)
    folder=tr.folder(root/'target20')
    paths,changes=verify(root,tr,lines,bank,ref,2,resume=origin)
    for a,b in zip(changes,data['changes'],strict=True):
        assert a['sha']==b['sha'] and a['fit']['current']==b['network']
        assert a['fit']['at']==b['at'] and a['fit']['seed']==454731+320000+b['at']
    ranks=[]
    for j,s in enumerate(SEEDS):
        record=load(folder/f'{tr.arm}-{s}.pt')
        assert data['first'][j]==first_draws(record,name)
        del record
        ranks.append(read_rank(tr,j,folder,bank,ref,risk.numpy(),lines,series[s],paths,resume=entry))
    count=np.sum([r['by_task'] for r in ranks],axis=0)
    w=np.sum([r['weighted_by_task'] for r in ranks],axis=0)
    steps,done,failed,safety=map(int,count.sum(0))
    totals,=[json.loads(s.split(' ',2)[2]) for s in lines if s.startswith('TRAIN_END ')]
    assert steps==n*STEPS and done==totals[1] and 0<=totals[3]+failed-done<=safety<=failed
    if tr.arm=='tree':
        copies=[r['branches']['copies'] for r in ranks]
        cuts=[series[s][points[-1]][3] for s in SEEDS]
        assert f'JOINT_COUNTS {n*32} {copies} {cuts}' in lines
        assert f'SPLIT_FINAL {n*32} {sum(copies)} {copies}' in lines
        for j,r in enumerate(ranks):
            assert sum(row[-1] for row in r['branches']['by_task'])==cuts[j]
            assert r['branches']['cross_task']>0
    if n==UPDATES:
        a=np.asarray(data['training'])
        assert np.array_equal(count,np.column_stack((a[:,0],a[:,1],a[:,1]-a[:,2],a[:,3])))
        for k,i in [('weighted_steps',0),('weighted_failed',2)]:
            logged=np.sum([[v[k] for v in row] for row in progress(lines,'control',n)['RISK_WINDOW']],axis=0)
            np.testing.assert_allclose(w[:,i],logged,rtol=1.e-9,atol=1.e-8)
    info=dict(steps=steps,completed=done,failed=failed,safety=safety,timeout=failed-safety,
              raw_per_10k=failed*10000/steps,unique_failed_starts=sum(r['unique_failed_starts'] for r in ranks),
              by_task=count.tolist(),weighted_by_task=w.tolist(),draws=np.sum([r['draws'] for r in ranks],axis=0).tolist())
    data.update(start=entry['actor'],updates=n,initial_lr=entry['lr'],prefix=data['log'],log=digest(log),
                reference=ref,total=info,ranks=ranks,refresh=changes,model=model,training=[series[s][points[-1]] for s in SEEDS])
    return data


if __name__=='__main__':
    assert len(sys.argv)==4
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),allow_nan=False,indent=2))

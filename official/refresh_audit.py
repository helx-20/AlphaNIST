"""Reconcile online refresh batches with PPO terminals and reproduce both CPU fits."""
import json
from pathlib import Path
import sys
import torch

from refresh_fit import samples, signature, train
from refresh_samples import schedule, N, validate
from risk_coverage import FIELDS
from state_risk import digest, load

PRETRAINED='426e2dbb4927af0f1f3024757a50d9baf0def03afa06d49e68872fe370099ea2'


def reconcile(data,coverage,cells,c,n=N):
    """One-to-one match of all failed paths, including copies of the same opening."""
    m=data['meta'].long()
    held=validate(data,c,n)
    assert torch.equal(cells[m[:,2]].long()%5,m[:,7])
    assert coverage['n']==n and coverage['loss'] and coverage['ticks']>=c.at
    assert tuple(coverage['fields'])==FIELDS
    rows=coverage['rows']
    # Column six is the unused counterfactual draw. Full-loss training uses every row.
    assert (rows[:,0].diff()>0).all() and (rows[:,5]>0).all()
    assert ((rows[:,5]-rows[:,6]).abs()<1+1e-9).all()
    assert torch.equal(rows[:,:4],rows[:,:4].long().double())
    born=rows[:,1].long()//n
    rows=rows[(born>=c.start)&(born<c.stop)]
    f=m[m[:,5]!=0]
    assert torch.equal(f[:,:3],rows[:,:3].long())
    assert torch.equal((f[:,5]==1).long(),rows[:,3].long())
    assert torch.equal(f[:,6].float()/12,rows[:,4].float())
    assert torch.equal(rows[:,4],rows[:,4].float().double())
    # No open path may cross from the fit set into the hold-out.
    assert len(m[:,1].unique())==len(m[held,1].unique())+len(m[~held,1].unique())
    return dict(checked=len(m),failures=len(f),safety=int(rows[:,3].sum()),
                copies=len(m)-len(m[:,1].unique()),held=int(held.sum()))


def events(lines,states,hashes,times):
    expected=[]
    for r in range(2):
        expected.append(f'REFRESH_START {r} {states[0]} {times[0]} {times[1]}')
    for i,tick in enumerate(times):
        expected.append(f'REFRESH_FIT {tick}')
        expected.extend(f'REFRESH_READY {r} {tick} {states[i+1]} {hashes[i]}' for r in range(2))
    expected.extend(f'REFRESH_DONE {r} {states[1]} {states[2]}' for r in range(2))
    seen=[line for line in lines if line.startswith('REFRESH_')]
    assert sorted(seen)==sorted(expected)
    assert all(seen[i].split()[0]==x.split()[0] for i,x in enumerate(expected))
    assert len(set(states))==3


def replay(root,trial,count,coverage=False):
    assert count in (1,2) and trial.name=='mean' and trial.offset==1000
    d=trial.folder(root)
    path=root.parent/'rollouts/StableEqual20.pt'
    assert digest(path)==PRETRAINED
    old=load(path)['model']
    states=[signature(old)]
    report=[]
    hashes=[]
    for c in schedule(trial.updates)[:count]:
        paths=samples(d,c.at)
        model=d/f'risk-{c.at}.pt'
        saved=load(model)
        summary=saved['summary']
        assert summary==json.loads(model.with_suffix('.json').read_bytes())
        assert summary['previous']==states[-1] and summary['at']==c.at
        assert signature(saved['model'])==summary['current']
        threads=summary['threads']
        assert 1<=threads<=16
        torch.set_num_threads(threads)
        reproduction=train(old,paths,c)
        assert signature(reproduction['model'])==summary['current']
        assert reproduction['summary']==summary
        audit=[]
        if coverage:
            for rank,(seed,origin) in enumerate(zip(trial.seeds,trial.catalogs,strict=True)):
                cells=load(d/f'catalog-{origin}.pt')['cells']
                proof=d/f'coverage-tree-{seed}.pt'
                rec=reconcile(load(paths[rank]),load(proof),cells,c)
                audit.append(dict(rank=rank,seed=seed,coverage=digest(proof),**rec))
        hashes.append(digest(model))
        states.append(summary['current'])
        old=saved['model']
        report.append(dict(summary=summary,sha=hashes[-1],ppo=audit))
    log=Path(trial.stem+'.log')
    if coverage:
        assert count==2
        events(log.read_text().splitlines(),states,hashes,[c.at for c in schedule(trial.updates)])
    return report


def result(root,trial):
    from search_training import run
    rec=run(root,trial)
    fixed=Path(trial.stem.replace('RefreshMean','ExtendMean')+'.json')
    prior=json.loads(fixed.read_bytes())
    assert prior['log']==digest(Path(prior['stem']+'.log'))
    for k in ('arm','name','start','updates','initial_lr','entropy','solver_faults'):
        assert rec[k]==prior[k],k
    assert rec['total']['steps']==prior['total']['steps']==262144*trial.updates
    for a,b in zip(rec['ranks'],prior['ranks'],strict=True):
        for k in ('seed','bank','material','initial'):
            assert a[k]==b[k],k
    report=replay(root,trial,2,True)
    for r in report:
        assert [x['coverage'] for x in r['ppo']]==[x['coverage'] for x in rec['ranks']]
    return dict(training=rec,reference=digest(fixed),base=PRETRAINED,refresh=report)


if __name__=='__main__':
    # Reconstruct the isolated trial definition before running this module.
    from search_trial import Trial
    root=Path(sys.argv[1])
    u=int(sys.argv[2])
    t=Trial('mean',974 if u==36 else 68,u,1000)
    assert t.stem.startswith('RefreshMean') and len(sys.argv) in (3,4)
    data=result(root,t) if len(sys.argv)==3 else replay(root,t,int(sys.argv[3]))
    print(json.dumps(data,indent=2,allow_nan=False))

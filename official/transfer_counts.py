"""Transport the same fixed slot proposals to the ordinary zero-bonus training trace."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from search_trial import Trial
from slot_projection import CAUSES,factors,report,PSEUDO
from state_risk import digest,load
from tree_slots import SLOT_FIELDS,summarize_slots


def transport(r,steps,n,outcomes):
    """Per-slot action exposure includes the work on episodes unfinished at cutoff."""
    assert r.ndim==2 and r.shape[1]==len(steps)==len(n)==len(outcomes)
    assert steps.ndim==n.ndim==1 and outcomes.ndim==2
    assert ((steps>=n)&(n>=0)).all() and steps.sum()>0 and n.sum()>0
    assert ((outcomes>=0)&(outcomes<=n[:,None])).all()
    assert np.isfinite(r).all() and (r>=.5-1.e-12).all()
    assert (r[0]==1).all()
    cost=(r@steps)[:,None]
    return dict(raw=1.e4*(r@outcomes)/cost,mass=1.e4*outcomes.sum(0)[None,:]/cost,
                second=1.e4*((1./r)@outcomes)/cost,episodes=1.e4*n.sum()/cost[:,0])


def check(a,catalog,worker):
    assert a['bank']==digest(catalog) and a['seed']==worker
    assert a['ticks']==32000 and a['mode']=='control' and torch.equal(a['p'],a['q'])
    cells=load(catalog)['cells']
    slots=a['slots']
    assert torch.equal(cells,slots['cells']) and slots['fields']==list(SLOT_FIELDS)
    summarize_slots(slots,worker-66)
    v=slots['counts']
    assert not v[[0,2]].any() and v[1,:,0].sum()==32000*4096
    return cells,v[1]


def rank(root,seed,summary,old):
    trial=Trial('ordinary',66,1000)
    prior=root/'runA'
    now=trial.folder(root)
    src,dst=(folder/f'control-{seed}.pt' for folder in (prior,now))
    assert old['history']==digest(src) and old['catalog']==digest(prior/f'catalog-{seed}.pt')
    assert summary['record']==digest(dst) and summary['bank']==old['catalog']
    assert digest(now/f'catalog-{seed}.pt')==old['catalog']
    left,right=load(src),load(dst)
    for k in ('initial','bank','material','seed'):
        assert left[k]==right[k]==summary[k]
    c,hist=check(left,prior/f'catalog-{seed}.pt',seed)
    cells,data=check(right,now/f'catalog-{seed}.pt',seed)
    assert torch.equal(c,cells)
    names,r,p=factors(c,hist)
    np.testing.assert_allclose(r@p,1.,rtol=0.,atol=1.e-11)
    steps,n,failed,safe,_,_,_,early=data.numpy().astype(float).T
    bad=np.stack([safe,safe-early,failed-safe,failed],1)
    assert (n>=2).all()
    stats=transport(r,steps,n,bad)
    # Weight each observed failure by the share of other trials at its slot that succeeded.
    any_ok=failed*(n-failed)/(n-1)
    mixed=transport(r,steps,n,any_ok[:,None])
    rec=dict(seed=seed,source=digest(src),trace=digest(dst),catalog=old['catalog'],
             completions=int(n.sum()),steps=int(steps.sum()),failed=int(failed.sum()),
             observed=bad.sum(0).astype(int).tolist(),slots_with_failure=int((failed>0).sum()),
             no_success_slots=int((n==failed).sum()),no_success_failures=int(failed[n==failed].sum()),
             top_82_failures=int(np.sort(failed)[-82:].sum()),
             failure_then_success=float(any_ok.sum()))
    return names,stats,mixed['raw'].flatten(),rec


def run(target):
    here=Path(__file__).parent
    source=here/'slotProjection53.json'
    trial=Trial('ordinary',66,1000)
    check_path=Path(trial.stem+'.json')
    audited=json.loads(check_path.read_text())
    assert audited['name']=='ordinary' and audited['entropy']==0 and audited['solver_faults']==0
    assert audited['log']==digest(Path(trial.stem+'.log'))
    old=json.loads(source.read_text())
    assert old['causes']==list(CAUSES) and old['prior_episodes']==PSEUDO
    rows=[rank(target,s,audited['ranks'][j],old['ranks'][j]) for j,s in enumerate(trial.seeds)]
    assert rows[0][0]==rows[1][0]
    table=report([a[1] for a in rows],rows[0][0])
    mix=np.mean([a[2] for a in rows],axis=0)
    for i,item in enumerate(table.values()):
        item['failure_then_success_per_10k']=float(mix[i])
        item['failure_then_success_ratio']=float(mix[i]/mix[0])
    records=[a[3] for a in rows]
    for key,c in [('steps','steps'),('completions','done'),('failed','failed')]:
        assert sum(r[key] for r in records)==audited['total'][c]
    assert abs(table['uniform']['failed']['raw']-audited['total']['failed_per_10k'])<1.e-10
    return dict(history=digest(source),control_model=audited['model']['sha'],control_log=audited['log'],
                causes=list(CAUSES),prior=PSEUDO,ranks=records,per_10k=table)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

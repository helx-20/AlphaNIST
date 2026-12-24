"""Audit uniform restarts on the private host with every reset and trajectory accounted for."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from wider_state import BANK,trace,ident,cut,UPDATES,PILOT,NAME,SEEDS,TABLE
from flat_source import origin,law,LR
from global_audit import reference,read_rank
from wider_state import verified
from light_report import checkpoint,progress,STEPS
from pool_catalog import check,score_table
from search_training import traces
from search_trial import Trial
from state_risk import digest,load
from target_training import fingerprint


def run(root,n):
    tag,count=ident(64000+n)
    assert n==count
    t=Trial(NAME,70,n)
    assert t.stem==tag and t.seeds==SEEDS and t.arm=='control' and t.entropy==.006
    path=Path(tag+'.log')
    raw=path.read_bytes()
    pilot=None
    if n==UPDATES:
        proof=Path(ident(64000+PILOT)[0]+'.json')
        pilot=json.loads(proof.read_bytes())
        assert pilot['log']==digest(proof.with_suffix('.log'))
    data=trace(cut(raw,64000+n),64000+n,pilot)
    if pilot is not None:
        data['pilot']=digest(proof)
    lines=raw.decode().splitlines()
    assert not any(x.startswith(('SOLVER_FAULT','Traceback','RuntimeError','AssertionError')) for x in lines)
    a,b=[Path(x.split()[1]) for x in lines if x.startswith('CONTINUE ')]
    assert a==b and origin(a)==data['parent']
    end=verified(path,64000+n)
    model=checkpoint(end,11000+n,.006)
    opt=load(end)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[data['lr']]
    assert all(torch.isfinite(y).all() for v in opt['state'].values() for y in v.values() if torch.is_tensor(y))
    bank=check(root,BANK)
    ref,risk=reference(root,bank)
    risk=np.ones_like(risk)
    p,q=score_table(bank['cells'],torch.from_numpy(risk))
    law(p,q,(p/q).float())
    tasks=bank['cells'].numpy()%5
    ref.update(table=TABLE,q=np.bincount(tasks,weights=q.numpy()).tolist(),
               min_ratio=float((p/q).min()),max_ratio=float((p/q).max()),expected_reset_ess=float(1/(p*p/q).sum()))
    stats,points=traces(t,lines)
    folder=t.folder(root/'target20')
    series=dict(seeds=SEEDS,ends=[],q=[],offsets=[[],[]],history=[[],[]],quota=0)
    ranks=[]
    for j,s in enumerate(SEEDS):
        f=folder/f'history-{s}.pt'
        assert digest(f)==data['history'][j] and load(f)==dict(seed=s,entries=[],after=[])
        d=load(folder/f'control-{s}.pt')
        assert torch.equal(d['p'],p) and torch.equal(d['q'],q)
        u=d['draw_summary']['uniforms'][:4096]
        ids=torch.searchsorted(q.cumsum(0),u,right=True)
        assert torch.equal(ids,d['first']) and torch.equal(d['draw_summary']['resets'][:4096,1],ids)
        assert data['first'][j]==[fingerprint([x]) for x in (u,ids,(p/q).float()[ids])]
        del d
        ranks.append(read_rank(t,j,folder,bank,ref,risk,lines,stats[s],series))
    count=np.sum([r['by_task'] for r in ranks],axis=0)
    w=np.sum([r['weighted_by_task'] for r in ranks],axis=0)
    steps,done,failed,safety=map(int,count.sum(0))
    final=data['observed']
    assert steps==n*STEPS and final[1]==done and 0<=final[3]+failed-done<=safety<=failed
    if n==UPDATES:
        a=np.asarray(data['training'])
        assert np.array_equal(count,np.column_stack((a[:,0],a[:,1],a[:,1]-a[:,2],a[:,3])))
        for k,i in [('weighted_steps',0),('weighted_failed',2)]:
            logged=np.sum([[v[k] for v in row] for row in progress(lines,'control',n)['RISK_WINDOW']],axis=0)
            np.testing.assert_allclose(w[:,i],logged,rtol=1.e-9,atol=1.e-8)
    total=dict(steps=steps,completed=done,failed=failed,safety=safety,timeout=failed-safety,
               raw_per_10k=failed*10000/steps,unique_failed_starts=sum(r['unique_failed_starts'] for r in ranks),
               by_task=count.tolist(),weighted_by_task=w.tolist(),draws=np.sum([r['draws'] for r in ranks],axis=0).tolist())
    data.update(start=data['parent'],initial_lr=LR,log=digest(path),model=model,ranks=ranks,reference=ref,total=total,
                diagnostics=[stats[s][points[-1]] for s in SEEDS])
    return data


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))

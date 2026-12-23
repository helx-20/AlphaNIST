"""Replay every reset and verify frozen start weights and the entropy schedule."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from cool_state import trace,cut,spec,MATCH_ENTROPY
from global_audit import reference,read_rank
from grow_audit import first_draws
from grow_source import parent_risk
from grow_state import BANK,REFERENCE
from light_report import checkpoint
from pool_catalog import check,score_table
from search_training import traces
from search_trial import Trial
from state_risk import load,digest
from target_training import fingerprint


def run(root,kind,n):
    tag,name,seeds,base,entry=spec(kind,n)
    tr=Trial(name,seeds[0],n)
    entropy=MATCH_ENTROPY.get(kind,0.)
    assert tr.stem==tag and tr.seeds==seeds and tr.arm=='control' and tr.entropy==entropy
    log=Path(tag+'.log')
    raw=log.read_bytes()
    prefix=cut(raw,n)
    data=trace(prefix,kind,n)
    lines=raw.decode().splitlines()
    assert not any(s.startswith(('SOLVER_FAULT','Traceback','RuntimeError','AssertionError')) for s in lines)
    start,other=[Path(x.split()[1]) for x in lines if x.startswith('CONTINUE ')]
    assert start==other and digest(start)==entry['actor']
    p=Path(prefix.splitlines()[-1].split()[1].decode())
    model=checkpoint(p,base+n-53000,entropy)
    opt=load(p)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[data['lr']]
    assert all(torch.isfinite(x).all() for v in opt['state'].values() for x in v.values() if torch.is_tensor(x))
    bank=check(root,BANK)
    ref,risk=reference(root,bank)
    assert ref['sha']==REFERENCE
    series=resume=None
    if base==58000:
        resume=entry
        origin=parent_risk(root,name,REFERENCE)
        risk=origin['scores'].numpy()
        p,q=score_table(bank['cells'],origin['scores'])
        if kind in MATCH_ENTROPY:
            from match_proof import uniform_table,draws
            q=uniform_table(p,q,entry)
        t=bank['cells']%5
        ref.update(model=entry['model'],risk=entry['risk'],ratio=entry['ratio'],table=fingerprint([p,q]),
                   mean_score=[float(risk[t.numpy()==k].mean()) for k in range(5)],
                   q=np.bincount(t.numpy(),weights=q.numpy()).tolist(),min_ratio=float((p/q).min()),
                   max_ratio=float((p/q).max()),expected_reset_ess=float(1/(p*p/q).sum()))
        if kind in MATCH_ENTROPY:
            ref.update(donor_table=entry['donor_table'],donor_ratio=entry['donor_ratio'],global_mass=0.)
            # The independent mixed-law replay yields exactly uniform probabilities for a constant input.
            risk=np.ones_like(risk)
        series=dict(seeds=seeds,ends=[],meta=[[],[]],cohorts=[],offsets=[[],[]],q=[])
    assert ref['table']==entry['table']
    stats,points=traces(tr,lines)
    folder=tr.folder(root/'target20')
    ranks=[]
    for j,s in enumerate(seeds):
        if resume:
            d=load(folder/f'control-{s}.pt')
            if kind in MATCH_ENTROPY:
                assert data['first'][j]==draws(d,p,q,s)
            else:
                assert data['first'][j]==first_draws(d,name)
            assert d['draw_summary']['after']==[]
            del d
        ranks.append(read_rank(tr,j,folder,bank,ref,risk,lines,stats[s],series,resume=resume))
    count=np.sum([r['by_task'] for r in ranks],axis=0)
    w=np.sum([r['weighted_by_task'] for r in ranks],axis=0)
    steps,done,failed,safety=map(int,count.sum(0))
    final=data['observed']
    assert steps==n*262144 and final[1]==done and 0<=final[3]+failed-done<=safety<=failed
    if n==1000:
        u=np.asarray(data['training'])
        assert np.array_equal(count,np.column_stack((u[:,0],u[:,1],u[:,1]-u[:,2],u[:,3])))
        pilot=Path(spec(kind,40)[0]+'.json')
        proof=json.loads(pilot.read_bytes())
        assert proof['log']==digest(pilot.with_suffix('.log'))
        for k in ('code','method','kind','base','start','entropy','seeds','initial','first','table','initial_lr'):
            assert proof[k]==data[k]
        data.update(pilot=digest(pilot))
    total=dict(steps=steps,completed=done,failed=failed,safety=safety,timeout=failed-safety,
               raw_per_10k=failed*10000/steps,unique_failed_starts=sum(r['unique_failed_starts'] for r in ranks),
               by_task=count.tolist(),weighted_by_task=w.tolist(),draws=np.sum([r['draws'] for r in ranks],axis=0).tolist())
    data.update(log=digest(log),model=model,ranks=ranks,reference=ref,total=total,
                diagnostics=[stats[s][points[-1]] for s in seeds])
    return data


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))

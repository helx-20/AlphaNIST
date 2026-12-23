"""Verify the activated law, branches, exact optimizer source and empirical weights for each restart."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch

from finish_lock import SEEDS,FIRST,BASE,PILOT,STEPS,spec
from finish_state import doc,trace,cut,agree,BANK,REFERENCE
from global_audit import reference,read_rank
from grow_source import PARENTS,parent_risk
from light_report import checkpoint,progress
from match_proof import uniform_table
from pool_catalog import check,score_table
from search_trial import Trial
from search_training import traces
from state_risk import load,digest
from target_training import fingerprint


def sequence(raw,p,q,seed,entry):
    assert raw['seed']==seed and raw['mode']==entry['mode']
    assert torch.equal(raw['p'],p) and torch.equal(raw['q'],q)
    assert fingerprint([p,q])==entry['table'] and fingerprint([(p/q).float()])==entry['ratio']
    d=raw['draw_summary']
    assert d['seed']==seed+760000 and d['after']==[] and torch.equal(d['versions'],q[None])
    u=d['uniforms']
    log=d['resets']
    assert u.shape==(d['total'],) and u.dtype==torch.float64 and len(u)>=4096
    assert log.shape==(len(u),2) and torch.equal(log[:4096,0],torch.arange(4096))
    assert (u>=0).all() and (u<1).all() and torch.isfinite(u).all()
    cdf=q.cumsum(0)
    cdf[-1]=1.
    ids=torch.searchsorted(cdf,u,right=True)
    assert torch.equal(log[:,1],ids) and torch.equal(raw['first'],ids[:4096])
    if entry['uniform']:
        assert torch.equal(ids,(u*len(q)).long())
    triplet=[fingerprint([v]) for v in (u[:4096],ids[:4096],(p/q).float()[ids[:4096]])]
    return u,ids,triplet


def run(root,name,n):
    entries,stamp=doc()
    assert entries==PARENTS
    parent=entries[name]
    tag,arm=spec(name,n)
    tr=Trial(name,FIRST,n)
    assert tr.stem==tag and tr.arm==arm and tr.seeds==SEEDS and tr.entropy==0.
    log=Path(tag+'.log')
    raw=log.read_bytes()
    lines=raw.decode().splitlines()
    assert not any(x.startswith(('Traceback','RuntimeError','AssertionError','SOLVER_FAULT')) for x in lines)
    prefix=cut(raw,n)
    data=trace(prefix,name,n,entries)
    if n==STEPS:
        pilot=Path(spec(name,PILOT)[0]+'.json')
        smoke=json.loads(pilot.read_bytes())
        assert smoke['log']==digest(pilot.with_suffix('.log')) and smoke['anchors']==stamp
        agree(smoke,data)
        data.update(pilot=digest(pilot))
    src,other=[Path(x.split()[1]) for x in lines if x.startswith('CONTINUE ')]
    assert src==other and digest(src)==parent['actor']
    assert digest(Path(parent['job']+'.json'))==parent['audit']
    assert checkpoint(src,BASE-53000,.006)['optimizer_steps']==1280020
    assert [g['lr'] for g in load(src)['optimizer_state_dict']['param_groups']]==[parent['lr']]
    end=Path(prefix.splitlines()[-1].split()[1].decode())
    model=checkpoint(end,BASE+n-53000,0.)
    opt=load(end)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[data['lr']]
    assert all(torch.isfinite(x).all() for v in opt['state'].values() for x in v.values() if torch.is_tensor(x))
    bank=check(root,BANK)
    ref,_=reference(root,bank)
    assert ref['sha']==REFERENCE
    origin=parent_risk(root,name,REFERENCE)
    scores=origin['scores']
    p,donor=score_table(bank['cells'],scores)
    assert fingerprint([p,donor])==parent['donor_table']
    assert fingerprint([(p/donor).float()])==parent['donor_ratio']
    q=uniform_table(p,donor,parent) if parent['uniform'] else donor
    tasks=bank['cells']%5
    ref.update(model=parent['model'],risk=parent['risk'],ratio=parent['ratio'],table=fingerprint([p,q]),
               donor_table=parent['donor_table'],donor_ratio=parent['donor_ratio'],global_mass=0. if parent['uniform'] else .5,
               mean_score=[float(scores[tasks==i].mean()) for i in range(5)],
               q=np.bincount(tasks.numpy(),weights=q.numpy()).tolist(),min_ratio=float((p/q).min()),
               max_ratio=float((p/q).max()),expected_reset_ess=float(1/(p*p/q).sum()))
    assert ref['table']==parent['table']
    # Reconstruct the uniform law independently with a constant score vector.
    replay=np.ones_like(scores.numpy()) if parent['uniform'] else scores.numpy()
    series=dict(seeds=SEEDS,ends=[],meta=[[],[]],cohorts=[],offsets=[[],[]],q=[])
    stats,points=traces(SimpleNamespace(name='softtime' if arm=='tree' else 'ordinary',
                       stem=tag,seeds=SEEDS,entropy=0.,updates=n),lines)
    folder=tr.folder(root/'target20')
    ranks=[]
    for j,s in enumerate(SEEDS):
        record=load(folder/f'{arm}-{s}.pt')
        u,ids,first=sequence(record,p,q,s,parent)
        assert first==data['first'][j]
        del record,u,ids
        row=read_rank(tr,j,folder,bank,ref,replay,lines,stats[s],series,resume=parent)
        assert [row['stream'],row['batch0']]==first[:2]
        ranks.append(row)
    count=np.sum([r['by_task'] for r in ranks],axis=0)
    weighted=np.sum([r['weighted_by_task'] for r in ranks],axis=0)
    steps,done,failed,safety=map(int,count.sum(0))
    final=data['observed']
    assert steps==n*262144 and final[1]==done and 0<=final[3]+failed-done<=safety<=failed
    if arm=='tree':
        copies=[r['branches']['copies'] for r in ranks]
        cuts=[stats[s][points[-1]][3] for s in SEEDS]
        assert f'JOINT_COUNTS {n*32} {copies} {cuts}' in lines
        assert f'SPLIT_FINAL {n*32} {sum(copies)} {copies}' in lines
        for j,r in enumerate(ranks):
            assert sum(row[-1] for row in r['branches']['by_task'])==cuts[j]
            assert r['branches']['cross_task']>0
    else:
        assert all(not r['branches'] for r in ranks)
    if n==STEPS:
        z=np.asarray(data['training'])
        assert np.array_equal(count,np.column_stack((z[:,0],z[:,1],z[:,1]-z[:,2],z[:,3])))
        for key,i in [('weighted_steps',0),('weighted_failed',2)]:
            values=np.sum([[v[key] for v in win] for win in progress(lines,'control',n)['RISK_WINDOW']],axis=0)
            np.testing.assert_allclose(weighted[:,i],values,rtol=1.e-9,atol=1.e-8)
    total=dict(steps=steps,completed=done,failed=failed,safety=safety,timeout=failed-safety,
               raw_per_10k=failed*10000/steps,unique_failed_starts=sum(r['unique_failed_starts'] for r in ranks),
               by_task=count.tolist(),weighted_by_task=weighted.tolist(),draws=np.sum([r['draws'] for r in ranks],axis=0).tolist())
    data.update(anchors=stamp,log=digest(log),model=model,ranks=ranks,reference=ref,total=total,
                diagnostics=[stats[s][points[-1]] for s in SEEDS])
    return data


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))

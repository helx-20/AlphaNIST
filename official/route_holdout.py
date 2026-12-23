"""Sealed thresholds first. Then compare the two replayed mixtures to both native endpoints."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from five_development import run as official
from fixed_five import STAMP,TASKS,SEEDS,verify
from global_suite import ARMS,run as suite
from catalog_suite import METHODS,study
from long_panel import read_lanes,indicators
from refresh_endpoint import compare
from route_evidence import read,totals
from route_selection import lock
from route_pilot import contrast
from search_scoring import batch
from state_risk import digest


def summarize(panel,slots,reps=5000):
    assert set(panel)=={'old','new','start','step'}
    assert all(v.shape==(2,*slots.shape) for v in panel.values())
    counts={}
    for k,(y,t) in panel.items():
        data=indicators(y,t)
        counts[k]=dict(success=int(data['clean'].sum()),macro=float(data['clean'].mean()),
                       by_task={a:v.sum((0,2)).tolist() for a,v in data.items()})
    pairs={}
    for r,c in [('old','new'),('old','start'),('new','start'),('old','step'),('new','step'),('start','step')]:
        row=compare(panel,slots,r,c,reps)
        a=row['outcomes']['clean']
        assert a['net']==counts[c]['success']-counts[r]['success']
        assert a['net']==sum(a['by_bank'])==sum(a['by_task'])==a['won']-a['lost']
        pairs[c+'_minus_'+r]=row
    return dict(counts=counts,pairs=pairs)


def mixed(root,name,mode,selected,proof,rows,slots):
    threshold=selected['interior'][mode]['level']
    assert 0<=threshold<1
    stamps=[]
    chunks=[]
    routes=[]
    first=[]
    for seed,manifest,ids in zip(SEEDS,rows,slots,strict=True):
        r,x=read(root,name,mode,threshold,seed)
        s=r['spec']
        assert s['kind']=='test' and s['seed']==seed==manifest['seed']
        assert s['LOCK64']==proof and s['bank']==manifest['bank'] and r['initial']==manifest['initial']
        assert all(s[t]==v for t,v in selected['proof'].items())
        # Require a complete panel for this equal-size bootstrap. Never replace missing solver-fault outcomes.
        assert r['excluded']==0 and np.array_equal(x['lane'],np.arange(20480))
        pack=lambda v:batch(v.reshape(8,2560))
        assert np.array_equal(ids,pack(x['slot']))
        assert np.array_equal(pack(x['task']),np.repeat(np.arange(5)[:,None],4096,1))
        routes.append({k:pack(v) for k,v in x['trace'].items()})
        assert np.array_equal(x['trace']['initial_new'],x['start']>threshold)
        chunks.append(np.stack((pack(x['y']),pack(x['length']))))
        first.append(pack(x['start']))
        stamps.append(dict(seed=seed,threshold=threshold,trials=r['record'],stats=r['routing']))
    actions={k:np.stack([v[k] for v in routes]) for k in routes[0]}
    aggregate=totals({k:v.ravel() for k,v in actions.items()})
    per_task=[totals({k:v[:,j].ravel() for k,v in actions.items()}) for j in range(5)]
    for key in ('actions','new','switches','changed','multiple','new_at_start','to_new','to_old'):
        assert aggregate[key]==sum(t[key] for t in per_task)==sum(r['stats'][key] for r in stamps)
    a=np.stack(chunks,axis=1)
    assert np.array_equal(a[1],actions['actions'])
    if mode=='start':
        assert not aggregate['changed'] and not aggregate['switches']
        assert np.array_equal(actions['new'],actions['actions']*actions['initial_new'])
    report=dict(level=threshold,records=stamps,pooled=aggregate,by_task=per_task)
    return report,a,np.stack(first),actions


def diagnose(panel,actions):
    """Describe where switches occurred. These subgroups are downstream of the policy choice."""
    report={}
    for mode,trace in actions.items():
        first=trace['initial_new'].astype(bool)
        never=trace['new']==0
        always=trace['actions']==trace['new']
        multi=trace['switches']>=2
        once=trace['switches']==1
        masks={'always_old':never,'always_new':always,'one_old_to_new':once&~first,
               'one_new_to_old':once&first,'multiple':multi}
        assert np.all(sum(m.astype(int) for m in masks.values())==1)
        actual=panel[mode][0]
        def compare_to(b):
            return {k:contrast(panel[b][0][m],actual[m]) for k,m in masks.items()}
        counterfactual=np.where(first[None],panel['new'],panel['old'])
        detail=dict(vs_old=compare_to('old'),vs_new=compare_to('new'))
        if mode=='start':
            detail.update(vs_counterfactual=contrast(counterfactual[0].ravel(),actual.ravel()),
                          mismatched_length=int((counterfactual[1]!=panel[mode][1]).sum()))
        report[mode]=detail
    return report


def chosen(selection,mode):
    decision=selection['decision'][mode]
    key={1.:'old',-1.:'new'}.get(decision['level'],mode)
    assert decision==selection['pooled'][key]
    return key


def suite_for(name):
    if name in [m+'59' for m in ARMS]:
        return suite
    assert name in [m+'59' for m in METHODS]
    return study


def run(root,name):
    evaluate=suite_for(name)
    file=Path('routeLock64-'+name+'.json')
    proof=digest(file)
    selected=json.loads(file.read_bytes())
    assert selected==lock(root,name) and proof==digest(file)
    preferred={k:chosen(selected,k) for k in ('start','step')}
    p=Path('officialFive.json')
    old=json.loads(p.read_bytes())
    assert old==official(root,55)
    native,ix=read_lanes(root,[old])
    fresh,models,slots=evaluate(root,59000)
    assert np.array_equal(slots,ix) and verify(fresh)==verify(old)
    rows=verify(fresh)
    assert old['totals']['official']['sha']==selected['proof']['old']
    assert fresh['totals'][name]['sha']==selected['proof']['new']
    panel={'old':native['official'],'new':models[name[:-2]]}
    reports={}
    actions={}
    start={}
    for k in ('start','step'):
        reports[k],panel[k],start[k],actions[k]=mixed(root,name,k,selected,proof,rows,slots)
    assert np.array_equal(start['start'],start['step'])
    summary=summarize(panel,slots)
    assert summary['counts']['old']['success']==100823
    assert summary['counts']['new']['success']==fresh['totals'][name]['success']
    assert digest(file)==proof
    return dict(manifest=STAMP,tasks=list(TASKS),seeds=list(SEEDS),trials=slots.size,slots=37530,
                validation_lock=proof,selected=preferred,models=selected['proof'],bootstrap=5000,
                routing=reports,diagnostics=diagnose(panel,actions),**summary)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))

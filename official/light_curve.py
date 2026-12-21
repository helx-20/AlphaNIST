"""Repeated, matched measurements for the long light-split comparison."""
import json
from pathlib import Path
import sys
import numpy as np
from actor_audit import exceed
from five import TASKS
from joint_compare import verified
from light_report import checkpoint, stem, START, STEPS
from matched import audit, compare, sha
from state_risk import load


def delta(before,after,slots):
    """Slot-paired change in a continuous statistic, retaining all checkpoint pairs."""
    assert before.shape==after.shape==slots.shape and slots.shape[0]==5
    assert np.isfinite(before).all() and np.isfinite(after).all()
    out=compare(before,after,slots)
    return {k:dict(pp=d['pp'],interval=d['interval']) for k,d in out.items()}


def decision(control,tree,slots):
    """Use the predeclared two-checkpoint averages, ignoring any incomplete pair."""
    n=min(len(control),len(tree))
    if n<6:
        return dict(status='collect',points=n,required=6)
    end=n-n%2
    def mean_pair(rows,k):
        return (rows[k-2].astype(float)+rows[k-1])/2
    c0,c1=(mean_pair(control,k) for k in (end-2,end))
    t0,t1=(mean_pair(tree,k) for k in (end-2,end))
    rows=dict(method=delta(t0,t1,slots),ordinary=delta(c0,c1,slots),
              gap=delta(t0-c0,t1-c1,slots))
    stats=[rows[tag]['macro']['pp'] for tag in ('method','gap')]
    tol=.2+1e-12
    status='level' if max(map(abs,stats))<=tol else ('rising' if max(stats)>tol else 'declining')
    return dict(status=status,points=n,earlier=[end-3,end-2],recent=[end-1,end],threshold_pp=.2,
                change=rows,method_recent=float(t1.mean()),ordinary_recent=float(c1.mean()),
                gap_recent_pp=100*float((t1-c1).mean()),gap_recent=delta(c1,t1,slots))


def info(label,k):
    if label=='start':
        assert k==0
        p=Path(Path('stable.path').read_text().strip())
        assert sha(p)==START
        d=load(p)
        s=d['actor_state_dict']['distribution.std_param'].double().flatten()
        assert int(d['actor_state_dict']['obs_normalizer.count'])==8388739072 and s.shape==(8,)
        return 'valid-53000',p,dict(sha=START,arm_std=float(s[:7].mean()),gripper_std=float(s[7]),
                                    std=s.tolist(),observations=8388739072)
    name=stem(label)
    it=53000+1000*k
    log=Path(name+'.log')
    p=verified(log,it)
    tag=f'{name}-{it}'
    q=Path(f'quick-{tag}.log').read_text().splitlines()
    assert sum(s.startswith('EVAL_DONE 2560 ') for s in q)==8
    assert f'EVAL_VERIFIED {name} {it}' in q
    lines=log.read_text().splitlines()
    assert sorted(s for s in lines if s.startswith('LIGHT_START '))==[
        f'LIGHT_START {label} {seed} 53001 0.995 0.9 0.006 0.01' for seed in (66,67)]
    meta=checkpoint(p,1000*k)
    return tag,p,meta


def details(rows,stat,meta,ok):
    assert stat['sha']==meta['sha'] and ok.shape==(5,4096)
    raw=np.array([r['outcome'] for r in rows]).reshape(8,5,512,5).transpose(1,0,2,3).reshape(5,-1,5)
    age=np.array([r['length'] for r in rows]).reshape(8,5,512).transpose(1,0,2).reshape(5,-1)
    safe=raw[:,:,:3].any(2)
    clean=raw[:,:,3].astype(bool)&~safe
    assert np.array_equal(ok,clean)
    late=~clean&~safe
    assert raw[:,:,4][late].all()
    assert int(clean.sum())==round(20480*stat['macro'])
    assert list(stat['tasks'])==list(TASKS)
    for j,task in enumerate(TASKS):
        t=stat['tasks'][task]
        assert clean[j].sum()==t['success'] and late[j].sum()==t['timeout_only']
    clip=exceed(rows)
    return dict(telemetry=meta,success=int(ok.sum()),macro=float(ok.mean()),
                by_task=ok.sum(1).tolist(),safety=safe.sum(1).tolist(),timeout=late.sum(1).tolist(),
                clip=clip,clip_fraction=clip['over_09']/clip['actions'],
                mean_success_actions=float(age[clean].mean()) if clean.any() else None,
                rj45_success_actions=float(age[4,clean[4]].mean()) if clean[4].any() else None)


def run(root,nt,nc):
    assert 0<=nt<=6 and 0<=nc<=6
    labels=[('start',0)]+[(arm,k+1) for arm,n in [('tree',nt),('control',nc)] for k in range(n)]
    records=[info(arm,k) for arm,k in labels]
    keys,paths,metadata=zip(*records,strict=True)
    bank,stats,ys,slots=audit(root,paths,keys)
    old=json.loads(Path(__file__).with_name('jointComparison.json').read_text())
    assert bank==old['bank'] and stats[keys[0]]==old['stats'][keys[0]]
    assert len({v['sha'] for v in metadata})==len(labels)
    models={}
    outcomes=dict(tree=[],control=[])
    for (arm,k),tag,meta,ok in zip(labels,keys,metadata,ys,strict=True):
        name=arm if not k else arm+str(k)
        trials=json.loads((root/(tag+'.json')).read_text())['trials']
        row=details(trials,stats[tag],meta,ok)
        row.update(key=tag,record=sha(root/(tag+'.json')),updates=1000*k,steps=STEPS*1000*k)
        if k:
            row['vs_start']=compare(ys[0],ok,slots)
            if k>1:
                row['vs_previous']=compare(outcomes[arm][-1],ok,slots)
            outcomes[arm].append(ok)
        models[name]=row
    ct,tt=outcomes['control'],outcomes['tree']
    pairs=[compare(c,t,slots) for c,t in zip(ct,tt)]
    for k,pair in enumerate(pairs,1):
        net=models['tree'+str(k)]['success']-models['control'+str(k)]['success']
        assert abs(pair['macro']['pp']-net*100/20480)<1e-10
        assert net==sum(pair[j]['gained']-pair[j]['lost'] for j in TASKS)
    return dict(bank=bank,models=models,compared=pairs,decision=decision(ct,tt,slots),
                tasks=list(TASKS),n_trials=int(slots.size),visited=[len(np.unique(x)) for x in slots])


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),indent=2,allow_nan=False))

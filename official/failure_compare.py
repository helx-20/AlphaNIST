"""Pair zero / minus-one continuations and their original-reward references."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from failure_report import report
from five import TASKS
from joint_compare import verified
from joint_timing import diagnostics
from matched import audit,compare,sha
from paired_causes import validation
from state_risk import check_disjoint,load


KEYS=dict(start='valid-53000',old_control='TargetControlStableA-54000',
          old_loss='JointLossStableA-54000',control='FailControlStableA-54000',
          tree='FailJointStableA-54000')
MAIN=('control_minus_old_control','tree_minus_old_loss','tree_minus_control')
CUTOFFS=(100,200,350,375)


def change_of_gap(ys,slots):
    """Resample each slot just once across all four trained models."""
    a,b=ys['old_control'],ys['old_loss']
    c,d=ys['control'],ys['tree']
    for x in (a,b,c,d):
        assert x.shape==slots.shape and x.dtype.kind=='i' and np.isin(x,[0,1]).all()
    delta=compare(b-a,d-c,slots)
    # Contrasts can be +/-2. Sign counts would not be ordinary gains and losses.
    return {k:dict(pp=v['pp'],interval=v['interval']) for k,v in delta.items()}


def durations(age,y):
    assert age.shape==y.shape and y.shape[0]==len(TASKS)
    assert np.isin(y,[0,1]).all() and (age>=1).all() and (age<=375).all()
    def one(t,clean):
        lengths=t[clean.astype(bool)]
        return dict(success=int(clean.sum()),mean_actions=float(lengths.mean()) if lengths.size else None,
                    median_actions=float(np.median(lengths)) if lengths.size else None,
                    clean_through={str(k):int((lengths<=k).sum()) for k in CUTOFFS})
    return dict(all=one(age,y),tasks={k:one(t,ok) for k,t,ok in zip(TASKS,age,y,strict=True)})


def cutoff_changes(a,b,x,y,slots):
    """Both capped policies are scored again through the training horizon."""
    ok=(x==1)&(y==1)
    def common(mask,dt):
        z=dt[mask]
        return dict(both=int(z.size),mean_change=float(z.mean()) if z.size else None)
    diff=b-a
    return dict(all=common(ok,diff),rj45=common(ok[-1],diff[-1]),
                through_350=compare(x*(a<=350),y*(b<=350),slots))


def elapsed(bank,keys,ys,slots):
    assert TASKS[-1]=='rj45'
    times={}
    result={}
    for label,key in keys.items():
        trials=json.loads((bank/(key+'.json')).read_text())['trials']
        assert all(r['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
                   for r in trials)
        def array(k):
            v=np.array([r[k] for r in trials])
            assert v.shape==(8,2560)
            return v.reshape(8,5,512).transpose(1,0,2).reshape(5,-1)
        assert np.array_equal(slots,array('slots'))
        times[label]=array('length')
        result[label]=durations(times[label],ys[label])
    pairs={}
    for tag in MAIN:
        b,a=tag.split('_minus_')
        if b in keys:
            pairs[tag]=cutoff_changes(times[a],times[b],ys[a],ys[b],slots)
    return dict(models=result,pairs=pairs)


def windows(log,ref=None):
    """Read raw terminations in 100-update windows, including simultaneous flags once."""
    from ast import literal_eval
    rows={}
    for s in log.read_text().splitlines():
        if s.startswith('FIVE_WINDOW '):
            _,t,raw=s.split(' ',2)
            t=int(t)
            if t>32000:
                continue
            assert t not in rows
            v=np.asarray(literal_eval(raw))
            assert v.shape==(5,5) and (v==v.astype(np.int64)).all() and (v>=0).all()
            assert v[:,0].sum()==3200*8192
            rows[t]=v.astype(np.int64)
    assert list(rows)==list(range(3200,32001,3200))
    a=np.stack(list(rows.values()))
    steps,done,clean,safety,flag=a.transpose(2,0,1)
    failures=done-clean
    timeout=failures-safety
    assert (timeout>=0).all() and (flag>=clean).all() and (flag-clean<=safety).all()
    if ref is not None:
        for i,t in enumerate(rows):
            cumulative=ref['objective']['cumulative'][t]
            result=np.array(cumulative).sum(0)
            counts=a[:i+1].sum((0,1))
            assert counts[:4].tolist()==result[:4].tolist() and counts[4]==result[2]+result[5]
            assert timeout[:i+1].sum()==result[4]
    def count(*fields):
        n,d,c,s,f=map(int,fields)
        return dict(steps=n,done=d,clean=c,safety=s,timeout=d-c-s,simultaneous=f-c,
                    completed_per_10k=1.e4*d/n,safety_per_10k=1.e4*s/n,timeout_per_10k=1.e4*(d-c-s)/n)
    return dict(all=count(*a.sum((0,1))),
                tasks={k:count(*line) for k,line in zip(TASKS,a.sum(0),strict=True)},
                windows=[count(*line) for line in a.sum(1)],
                task_windows={k:[count(*line) for line in mat]
                              for k,mat in zip(TASKS,a.transpose(1,0,2),strict=True)})


def match_training(label,new,base,old):
    original=base['exposure']['control'] if label=='control' else old['training']['loss']['exposure']
    assert new['start']==old['stats'][KEYS['start']]['sha']
    assert new['initial_lr']==base['training']['control']['initial_lr']==old['training']['loss']['initial_lr']
    assert new['steps']==262144000 and new['updates']==1000 and new['solver_faults']==0
    assert new['objective']['total']['faults']==0
    for cur,prev in zip(new['exposure']['ranks'],original['ranks'],strict=True):
        for k in ('seed','bank','material','initial'):
            assert cur[k]==prev[k],(label,k)
        if label=='tree':
            for k in ('model','sha','mix','period'):
                assert cur['proposal'][k]==prev['proposal'][k]
    if label=='tree':
        assert new['reduction']==old['training']['loss']['reduction']=='loss'
        assert new['score']==old['training']['loss']['score']
        for k in ('any','safety','timeout'):
            record=new['exposure']['coverage'][k]
            assert record['actual_unique']==record['raw']==new['exposure']['failure_weights'][k]['events']


def run(bank,root,arms):
    assert tuple(arms) in (('control',),('control','tree'))
    here=Path(__file__).parent
    base=json.loads((here/'target20.json').read_text())
    old=json.loads((here/'jointComparison.json').read_text())
    keys={k:v for k,v in KEYS.items() if k not in ('control','tree') or k in arms}
    names=list(keys)
    paths=[Path(Path('stable.path').read_text().strip())]
    logs={label:Path(tag.split('-')[0]+'.log') for label,tag in keys.items() if label!='start'}
    paths.extend(verified(log,54000) for log in logs.values())
    assert len({sha(p) for p in paths})==len(paths)
    train_banks=[load(root/'runA'/f'catalog-{s}.pt') for s in (66,67)]
    held=load(bank/'bank.pt')
    check_disjoint(*train_banks)
    for x in train_banks:
        check_disjoint(x,held)
    trained={}
    short={}
    for label in arms:
        r=report(root,label,1000)
        match_training(label,r,base,old)
        assert r['model']==sha(paths[names.index(label)])
        trained[label]=r
        s=report(root,label,36)
        assert s['start']==r['start'] and s['steps']==9437184
        compact={k:s[k] for k in ('steps','updates','optimizer','model','objective')}
        if label=='tree':
            assert r['optimizer']==trained['control']['optimizer']
            compact['copies']=s['forest']['counts']['copies']
            compact['cuts']=s['forest']['counts']['cuts']
        short[label]=compact
    progress={label:windows(log,trained.get(label)) for label,log in logs.items()}
    references=dict(old_control=base['training']['control'],old_loss=old['training']['loss']['training'])
    for label,value in progress.items():
        record=references[label] if label in references else trained[label]['training']
        for a,b in zip(value['windows'],record['windows'],strict=True):
            assert a['done']==b['done'] and a['safety']+a['timeout']==b['failed']
        assert value['all']['safety']==(base['exposure']['control'] if label=='old_control' else
                old['training']['loss']['exposure'] if label=='old_loss' else
                trained[label]['exposure'])['all']['safety']
    bank_sha,stats,ys,slots=audit(bank,paths,list(keys.values()))
    assert bank_sha==base['bank']==old['bank']
    for name in ('start','old_control','old_loss'):
        assert stats[keys[name]]==old['stats'][keys[name]]
    outcomes=dict(zip(names,ys,strict=True))
    pairs={name+'_minus_'+names[j]:compare(ys[j],ys[i],slots) for i,name in enumerate(names) for j in range(i)}
    assert pairs['old_loss_minus_old_control']==old['pairs']['loss_minus_control']
    causes=validation(bank,list(keys.values()),names,ys,slots,pairs)
    timing=diagnostics(bank,list(keys.values()),names,ys,slots,pairs)
    lengths=elapsed(bank,keys,outcomes,slots)
    result=dict(bank=bank_sha,keys=keys,stats=stats,pairs=pairs,validation_causes=causes,
                validation_timing=timing,completion=lengths,smoke=short,training=trained,
                progress=progress)
    if 'tree' in arms:
        delta=change_of_gap(outcomes,slots)
        for k,v in delta.items():
            np.testing.assert_allclose(v['pp'],pairs['tree_minus_control'][k]['pp']-
                      pairs['old_loss_minus_old_control'][k]['pp'],atol=1e-12)
        result['change_in_tree_gap_pp']=delta
    return result


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]),indent=2,allow_nan=False))

"""Audit fail-only continuations against the environment and PPO ledgers."""
from ast import literal_eval
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import torch
from draw_report import summarize
from dual_report import training
from joint_compare import compact,verified
from joint_report import analyze
from matched import sha
from target_report import exposure


def accounting(lines,ticks,seeds):
    """Read both ranks. The first control smoke logged the final totals separately."""
    assert sum(x=='FIVE_FAILURE 0.04 -25.0 finite' for x in lines)==2
    assert not any(x.startswith(('FIVE_OFFICIAL ','TASK_SHARE ')) for x in lines)
    assert sorted(x for x in lines if x.startswith('FAILURE_INIT '))==[
        f'FAILURE_INIT {s} 1.0 0.9 23 22 value_zero' for s in seeds]
    rows={}
    for line in lines:
        if line.startswith('FAILURE_COUNTS '):
            _,t,raw=line.split(' ',2)
            assert int(t) not in rows
            rows[int(t)]=literal_eval(raw)
    if not rows and ticks==1152:
        def old(s):
            prefix=f'FAILURE_TOTAL {s} {ticks} '
            entry,=[literal_eval(line[len(prefix):]) for line in lines if line.startswith(prefix)]
            return entry
        rows[ticks]=[old(s) for s in seeds]
    else:
        assert list(rows)==sorted({32,ticks,*range(3200,ticks+1,3200)})
    prev=np.zeros((2,8),dtype=np.int64)
    for t,table in rows.items():
        a=np.asarray(table)
        assert a.shape==(2,8) and a.dtype.kind=='i' and (a>=prev).all()
        assert (a[:,0]==4096*t).all() and not a[:,7].any()
        assert (a[:,1]==a[:,2:5].sum(1)).all() and (a[:,6]==a[:,3:5].sum(1)).all()
        assert (a[:,5]<=a[:,3]).all()
        prefix=f'AUDIT {t} '
        count,=[literal_eval(line[len(prefix):].split(' lr ')[0]) for line in lines if line.startswith(prefix)]
        assert count[0]==count[4]==0 and count[1]==a[:,1].sum()
        assert count[3]==a[:,2].sum()+a[:,5].sum()
        prev=a
    fields=('steps','done','clean','safety','timeout','simultaneous','negative','faults')
    return dict(fields=list(fields),cumulative=rows,total=dict(zip(fields,prev.sum(0).tolist(),strict=True)))


def verify_optimizer(model,start,updates,*,entropy=.006):
    assert entropy in (0.,.006)
    params=model.parent/'params'
    cfg=(params/'env.yaml').read_text()
    agent=(params/'agent.yaml').read_text().splitlines()
    assert 'is_finite_horizon: true' in cfg.splitlines()
    assert 'episode_length_s: 14.0' in cfg.splitlines()
    for setting in ('gamma: 1.0','lam: 0.9',f'entropy_coef: {entropy}','desired_kl: 0.01','num_learning_epochs: 5','num_mini_batches: 4'):
        assert agent.count('  '+setting)==1
    block=cfg.split('\nrewards:\n',1)[1].split('\nterminations:',1)[0]
    assert [line.strip() for line in block.splitlines() if line.startswith('  ') and not line.startswith('   ')]==[
        'failure:','solver_fault_reward:']
    assert 'func: failure_only:failure' in block and 'weight: -25.0' in block
    def info(path):
        x=torch.load(path,map_location='cpu',weights_only=False)
        assert x['iter']==int(path.stem.split('_')[1])
        a,c=x['actor_state_dict'],x['critic_state_dict']
        assert torch.equal(a['obs_normalizer.count'],c['obs_normalizer.count'])
        for w in [a,c]:
            assert all(torch.isfinite(y).all() for y in w.values())
        counts=Counter(int(v['step']) for v in x['optimizer_state_dict']['state'].values())
        return int(a['obs_normalizer.count']),counts
    n,h=info(start)
    (prior,params),=h.items()
    assert params==45 and prior==53001*20
    seen,end=info(model)
    assert seen==n+262144*updates
    assert end==Counter({prior+20*updates:23,20*updates:22})
    return dict(actor_steps=prior+20*updates,critic_steps=20*updates,observations=seen)


def report(base,arm,updates,*,warm=False,zero=False):
    assert not zero or warm
    assert updates in (36,1000) and arm in ('control','tree')
    smoke=updates==36
    assert not warm or arm=='control'
    seeds=(966,967) if smoke and not warm else (66,67)
    ticks=updates*32
    name='Control' if arm=='control' else 'Joint'
    stem=('smokeFail'+name+'A' if smoke else 'Fail'+name+'StableA')
    if warm:
        stem='smokeWarmControlA' if smoke else 'WarmControlStableA'
    if zero:
        stem='smokeWarmZeroA' if smoke else 'WarmZeroStableA'
    log=Path(stem+'.log')
    lines=log.read_text().splitlines()
    root=base/(('failureCheck' if smoke else 'failure')+arm.title())
    release=None
    warm_lines=sorted(x for x in lines if x.startswith('WARM_START '))
    entropy=sorted(x for x in lines if x.startswith('WARM_ENTROPY '))
    assert entropy==([f'WARM_ENTROPY {s} 0.0' for s in seeds] if zero else [])
    if warm:
        from warm_policy import approved
        private=base/'valueReplay/fit'
        gate_sha=sha(private/('fresh.json' if (private/'fresh.json').exists() else 'check.json'))
        checked,expected=approved(private,gate_sha)
        release=dict(check=gate_sha,variant=checked['selected'],artifact=checked['artifact'])
        assert warm_lines==[f"WARM_START {s} {release['variant']} {gate_sha} {release['artifact']}" for s in seeds]
        root=base/('warmCheck' if smoke else 'warmControl')
        if zero:
            root=base/('warmZeroCheck' if smoke else 'warmZeroControl')
    else:
        assert not warm_lines
    model=verified(log,53000+updates)
    start=Path(Path('stable.path').read_text().strip())
    assert sha(start)=='95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
    bills=accounting(lines,ticks,seeds)
    optimizer=verify_optimizer(model,start,updates,entropy=0. if zero else .006)
    if warm:
        from warm_model import ADJUST
        state=torch.load(model,map_location='cpu',weights_only=False)['critic_state_dict']
        assert state.keys()==expected.keys()
        if ADJUST in expected:
            assert torch.equal(state[ADJUST],expected[ADJUST])
    for s in seeds:
        file=f'catalog-{s}.pt'
        assert sha(root/file)==sha(base/('checkA' if smoke and not warm else 'runA')/file)
        if arm=='tree':
            file=f'proposal-{s}.pt'
            assert sha(root/file)==sha(base/('checkJoint' if smoke else 'jointA')/file)
    if arm=='tree':
        result=analyze(log,root,updates,updates,'loss',penalty=True)
    else:
        assert not any(x.startswith(('SPLIT_FINAL ','PPO_REDUCTION ','TREE_START ')) for x in lines)
        cont=[x.split() for x in lines if x.startswith('CONTINUE ')]
        assert len(cont)==2 and all(Path(x[1])==start and x[2:4]==['next','53001'] for x in cont)
        assert cont[0][5]==cont[1][5]
        result=dict(updates=updates,model=sha(model),start=sha(start),initial_lr=float(cont[0][5]),
                    solver_faults=0,steps=ticks*8192)
        row=None
        if not smoke:
            f,row=training(log,start,2,details=True)
            assert f==model
            row['draw_summary']=summarize(log,row,'control')
            result['training']=row
        result['exposure']=exposure(root,'control',row,ticks,seeds)
    e=result['exposure']
    stats=bills['total']
    assert e['all']['failed']==stats['negative'] and e['all']['safety']==stats['safety']
    assert e['draw']['total']==stats['done']+8192
    for j,r in enumerate(e['ranks']):
        assert r['seed']==seeds[j] and r['draw']['total']==bills['cumulative'][ticks][j][1]+4096
        assert any(x.startswith(f"TARGET_START {arm} {r['seed']} {r['bank']} {r['initial']} ") and
                   x.endswith(' age_zero') for x in lines)
        assert any(x.startswith(f"TARGET_END {arm} {r['seed']} {ticks} {r['draw']['total']} ") for x in lines)
    end,=[literal_eval(x.split(' ',2)[2]) for x in lines if x.startswith('TRAIN_END ')]
    assert end[0]==end[4]==0 and end[1]==stats['done'] and end[3]==stats['clean']+stats['simultaneous']
    assert sum(x.endswith(('CAP 0','CAP 0.0')) for x in lines)==2
    if not smoke:
        row=result['training']
        assert {p['sha'] for p in row['probes'].values()}=={sha(base.parent/'rollouts/StableScale20.pt')}
        assert row['all']['failed_terminal_appearances']==5*stats['negative']
        total=0
        for i,w in enumerate(row['windows'],1):
            total+=w['failed']
            assert total==sum(c[6] for c in bills['cumulative'][3200*i])
    result.update(objective=bills,optimizer=optimizer)
    if warm:
        result['warm']=release
        if zero:
            result['entropy_coef']=0.
    return compact(result)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==4 and sys.argv[2] in ('control','tree','warm','warm-zero')
    warm=sys.argv[2] in ('warm','warm-zero')
    print(json.dumps(report(Path(sys.argv[1]),'control' if warm else sys.argv[2],int(sys.argv[3]),
                            warm=warm,zero=sys.argv[2]=='warm-zero'),
                     indent=2,allow_nan=False))

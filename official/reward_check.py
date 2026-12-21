"""Check the success component of the official reward on the paired validation bank."""
import json
from pathlib import Path
import sys
import numpy as np
from joint_compare import verified
from matched import audit

GAMMA=.995


def read_config(model):
    """Check the saved settings used for each continuation, including its step time."""
    d=model.parent/'params'
    env=(d/'env.yaml').read_text()
    agent=(d/'agent.yaml').read_text().splitlines()
    for setting in ('gamma: 0.995','lam: 0.9','entropy_coef: 0.006'):
        assert agent.count('  '+setting)==1
    for setting in ('  dt: 0.01','decimation: 4','episode_length_s: 14.0','is_finite_horizon: false'):
        assert setting in env.splitlines()
    block=env.split('\nrewards:\n',1)[1].split('\nterminations:',1)[0]
    items={}
    for line in block.splitlines():
        if line.startswith('  ') and not line.startswith('   '):
            name=line.strip()[:-1]
        elif line.startswith('    weight:'):
            items[name]=float(line.split()[-1])
    assert items==dict(action_l2=-.0001,action_rate_l2=-.0001,joint_effort=-.0001,
                       early_termination=-.01,success_reward=25.,solver_fault_reward=1.)
    for token in ('contrib.nist.mdp.rewards:success_reward','term_keys: abnormal',
                  ':is_terminated_term',':action_l2_clamped',':action_rate_l2_clamped',
                  ':joint_torques_l2',':zero_reward_on_solver_fault'):
        assert token in block
    return dict(dt=.04,gamma=GAMMA,gae_lambda=.9,entropy_coef=.006,rate_weights=items)


def extract(flags,length,clean):
    assert flags.shape==length.shape+(5,) and length.shape==clean.shape
    assert np.isin(flags,[0,1]).all() and flags.any(-1).all()
    success=flags[...,3].astype(bool)
    assert np.array_equal(clean,success & ~flags[...,:3].any(-1))
    assert (length>=1).all() and (length<=375).all()
    return dict(clean=clean.astype(bool),flag=success,length=length,
                discounted=success*GAMMA**(length-1))


def metrics(a):
    mask=a['clean']
    flag=a['flag']
    t=a['length']
    assert mask.any()
    return dict(trials=t.size,clean=int(mask.sum()),flag=int(flag.sum()),
                simultaneous=int((flag&~mask).sum()),mean_steps=float(t[mask].mean()),
                median_steps=float(np.median(t[mask])),success_component=float(flag.mean()),
                discounted_success=float(a['discounted'].mean()),
                discounted_clean=float((a['discounted']*mask).mean()))


def paired(a,b):
    """Decompose the reward difference. Lengths use jointly clean successes."""
    both=a['clean']&b['clean']
    common=a['flag']&b['flag']
    delta=b['discounted']-a['discounted']
    timing=(common*delta).mean()
    gain=(~a['flag']*b['discounted']).mean()
    loss=(~b['flag']*a['discounted']).mean()
    np.testing.assert_allclose(timing+gain-loss,delta.mean(),atol=1e-14)
    diff=b['length']-a['length']
    assert both.any()
    return dict(both_clean=int(both.sum()),shared_mean_step_change=float(diff[both].mean()),
                discounted_change=float(delta.mean()),both_flag_change=float(timing),
                gained_component=float(gain),lost_component=float(loss))


def intervals(a,b,slots,repeats=5000):
    """Resample all occurrences of each visited slot together within a task."""
    rng=np.random.default_rng(7341)
    total=np.zeros((repeats,3))
    out={}
    for t,ids in enumerate(slots):
        _,ix=np.unique(ids,return_inverse=True)
        size=np.bincount(ix)
        ok=a['clean'][t]&b['clean'][t]
        changed=b['discounted'][t]-a['discounted'][t]
        dt=(b['length'][t]-a['length'][t])*ok
        rows=[size]+[np.bincount(ix,weights=x) for x in (changed,ok,dt)]
        series=[]
        for j in range(0,repeats,100):
            draw=rng.integers(0,len(size),size=(min(100,repeats-j),len(size)))
            n,r,shared,length=(x[draw].sum(1) for x in rows)
            # Keep equal task mass even when resampling slots changes trial counts.
            series.append(np.stack((r/n,shared/n,length/n),1))
        draws=np.concatenate(series)
        total+=draws
        if t==len(slots)-1:
            out['rj45']=draws
    total/=len(slots)
    out['all']=total
    assert (total[:,1]>0).all() and (out['rj45'][:,1]>0).all()
    def ci(x):
        return np.percentile(x,[2.5,97.5]).tolist()
    return {k:dict(discounted_change=ci(z[:,0]),shared_mean_step_change=ci(z[:,2]/z[:,1]))
            for k,z in out.items()}


def run(bank,report):
    keys=report['keys']
    assert keys['start']=='valid-53000' and 'control' in keys and 'loss' in keys
    start=Path(Path('stable.path').read_text().strip())
    models=[]
    for key in keys.values():
        stem,it=key.split('-')
        models.append(start if int(it)==53000 else verified(Path(stem+'.log'),int(it)))
    cfg=read_config(start)
    assert all(read_config(m)==cfg for m in models)
    digest,stats,ys,slots=audit(bank,models,list(keys.values()))
    assert report['bank']==digest and stats==report['stats']
    assert list(stats[keys['control']]['tasks'])[-1]=='rj45'
    z={}
    summary={}
    def sub(a):
        return {k:v[-1] for k,v in a.items()}
    for (label,key),y in zip(keys.items(),ys,strict=True):
        trials=json.loads((bank/(key+'.json')).read_text())['trials']
        assert all(r['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
                   for r in trials)
        def by_task(field):
            x=np.array([v[field] for v in trials])
            assert x.shape[:2]==(8,2560)
            return x.reshape(8,5,512,*x.shape[2:]).swapaxes(0,1).reshape(5,4096,*x.shape[2:])
        assert np.array_equal(by_task('slots'),slots)
        a=extract(by_task('outcome'),by_task('length'),y)
        z[label]=a
        summary[label]=dict(sha=stats[key]['sha'],all=metrics(a),rj45=metrics(sub(a)))
        assert summary[label]['all']['clean']==y.sum()
        assert summary[label]['rj45']['clean']==stats[key]['tasks']['rj45']['success']
    contrasts={}
    for lhs,rhs in [('control','start'),('loss','control'),('extended','control'),
                    ('extended','loss'),('draw','control'),('draw','loss')]:
        if lhs not in z:
            continue
        a,b=z[rhs],z[lhs]
        tag=lhs+'_minus_'+rhs
        record=dict(all=paired(a,b),rj45=paired(sub(a),sub(b)))
        ci=intervals(a,b,slots)
        for k,m in record.items():
            m['slot_interval']=ci[k]
            np.testing.assert_allclose(m['discounted_change'],
                summary[lhs][k]['discounted_success']-summary[rhs][k]['discounted_success'],atol=1e-14)
        contrasts[tag]=record
    return dict(bank=digest,config=cfg,models=summary,pairs=contrasts)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text())),indent=2,allow_nan=False))

"""Measure movement over 200 PPO updates on a fixed panel of old training observations.

This is between saved checkpoints. It does not reconstruct the adaptive KL
or the clipping fraction on the intervening PPO minibatches.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.distributions import Normal,kl_divergence

from actor_audit import inference,inputs,network,rates
from five_banks import BASE,locate
from joint_compare import verified
from light_report import checkpoint
from refresh_training import NAMES
from state_risk import digest,load


LOW=float(np.float32(1.e-5))
NEAR=float(np.nextafter(np.float32(1.e-5),np.float32(np.inf)))


def ends(lines,final,n):
    """Capture post-update rates as opposed to the pre-update AUDIT values."""
    values=[(int(x.split()[1]),float(x.split(' lr ')[1])) for x in lines if x.startswith('AUDIT ')]
    assert [i for i,v in values]==list(range(32,32*n+1,32))
    x=np.asarray([v for i,v in values[1:]]+[float(final)])
    assert np.isfinite(x).all() and (x>=LOW).all() and (x<=.010001).all()
    assert np.array_equal(x,x.astype('float32'))
    return values[0][1],x


def moving(first,last,ref,mask):
    """Mean change at the new scales, scale-only KL, and the same change at fixed scales."""
    x,a=first
    y,b=last
    assert x.shape==y.shape==(len(mask),8) and mask.dtype==torch.bool and mask.any()
    assert a.shape==b.shape==ref.shape==(8,)
    assert all(torch.isfinite(v).all() and (v>0).all() for v in (a,b,ref))
    u,v=x[mask],y[mask]
    diff=(u-v).square()
    shift=.5*diff/b.square()
    ratio=(a/b).square()
    size=.5*(ratio-1-ratio.log())
    direct=kl_divergence(Normal(u,a),Normal(v,b))
    torch.testing.assert_close(shift+size,direct,atol=1.e-11,rtol=1.e-11)
    mean=shift.mean(0)
    total=direct.sum(1)
    return dict(kl=float(total.mean()),median=float(total.median()),p90=float(torch.quantile(total,.9)),
                mean_term=float(mean.sum()),std_term=float(size.sum()),
                at_54k_scales=float((.5*diff/ref.square()).sum(1).mean()),
                arm_rms=float(diff[:,:7].mean().sqrt()),mean_j7=float(mean[6]),
                mean_grip=float(mean[7]))


def lr(file):
    rates={group['lr'] for group in load(file)['optimizer_state_dict']['param_groups']}
    value,=rates
    return float(value)


def arm(key,stem,obs,groups,net):
    train=Path(stem+'.json')
    log=train.with_suffix('.log')
    lines=log.read_text().splitlines()
    row=json.loads(train.read_bytes())
    special=key=='adaptive'
    assert row['log']==digest(log) and row['stem']==stem and not row['solver_faults']
    prev={'plain':'ordinary','fixed':'mean','fresh':'mean','adaptive':'official'}[key]
    start,sha,_=locate('original',prev)
    assert row['parent' if special else 'start']==sha
    assert [v['updates'] for v in row['trace']]==list(range(1200,6001,200))
    last=lr(verified(log,59000,offset=1000))
    first,after=ends(lines,last,5000)
    assert first==lr(start)
    stats=rates(lines,5000,last)
    entropy=.006 if special else 0.
    def prediction(path,at,sign):
        cfg=checkpoint(path,at-53000,entropy)
        assert sign==cfg['sha']
        pred=inference(net,obs,load(path)['actor_state_dict'])
        assert pred[1].tolist()==cfg['std']
        return pred
    old=prediction(start,54000,sha)
    ref=old[1]
    snapshots=[]
    for i,model in enumerate(row['trace']):
        k=200*(i+1)
        at=54000+k
        path=verified(log,at,offset=1000)
        assert after[k-1]==lr(path)
        new=prediction(path,at,model['sha'])
        delta={g:moving(old,new,ref,mask) for g,mask in groups.items()}
        window=after[k-200:k]
        snapshots.append(dict(at=at,sha=model['sha'],lr=float(after[k-1]),floor=int((window==LOW).sum()),
                              near=int((window<=NEAR).sum()),arm_std=float(new[1][:7].mean()),
                              grip_std=float(new[1][7]),shift=delta))
        old=new
    windows=[]
    for i in range(5):
        points=snapshots[5*i:5*i+5]
        s=after[i*1000:(i+1)*1000]
        def avg(group):
            return {k:float(np.mean([m['shift'][group][k] for m in points]))
                    for k in points[0]['shift'][group]}
        windows.append(dict(at=points[-1]['at'],near=int((s<=NEAR).sum()),floor=int((s==LOW).sum()),
                            arm_std=points[-1]['arm_std'],shift={g:avg(g) for g in groups}))
        assert windows[-1]['near']==sum(m['near'] for m in points)
    return dict(training=digest(train),initial=sha,initial_arm_std=float(ref[:7].mean()),
                lr=stats,snapshots=snapshots,windows=windows)


def run(root,adaptive):
    torch.manual_seed(75156)
    obs,groups,sources=inputs(root,BASE)
    net=network(obs)
    groups={k:groups[k] for k in ('uniform','guided','before_safety')}
    arms={'adaptive':'AdaptiveS68U5000'} if adaptive else NAMES
    data={key:arm(key,stem,obs,groups,net) for key,stem in arms.items()}
    return dict(sources=sources,n={k:int(m.sum()) for k,m in groups.items()},
                interval_updates=200,scale_reference=54000,low=LOW,near=NEAR,models=data)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('ordinary_segment','adaptive_segment')
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='adaptive_segment'),indent=2,allow_nan=False))

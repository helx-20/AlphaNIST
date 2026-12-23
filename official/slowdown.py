"""Describe a shared decline using fixed evaluation lanes and per-worker training logs."""
import json
from pathlib import Path
import sys
import numpy as np

from five import TASKS
from joint_compare import verified
from search_scoring import batch
from state_risk import digest

LOCK='29394292e287dc42f15f31ed1da49792bd1fc2cc55d8b317bf2f519b31d1f8f0'
TERMS=('action_l2','action_rate_l2','joint_effort','early_termination','success_reward','solver_fault_reward')
LABELS=('clean','unsafe','timeout')


def series(log):
    """These rank-zero logger summaries are neither discounted nor episode-weighted."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    f,=verified(log,59000,offset=1000).parent.glob('*tfevents*')
    data=EventAccumulator(str(f),size_guidance={'scalars':0}).Reload()
    terms={k:'Episode_Reward/'+k for k in TERMS}
    columns=dict(reward='Training/mean_reward',length='Training/mean_episode_length',
                 value='Loss/value',std='Model/mean_policy_std',lr='Optimizer/learning_rate')
    result=[]
    for key,tag in {**terms,**columns}.items():
        points=data.Scalars(tag)
        assert [p.step for p in points]==list(range(54001,59001))
        vals=np.array([p.value for p in points]).reshape(5,1000)
        assert np.isfinite(vals).all()
        # Isaac Lab divides averages over lanes reset together by max_episode_length_s.
        for i,v in enumerate(vals):
            if len(result)==i:
                result.append(dict(end=55000+i*1000))
            result[i][key]=float(v.mean())*(14 if key in terms else 1)
            if key=='lr':
                result[i]['lr_min']=float(v.min())
                result[i]['lr_max']=float(v.max())
    for row in result:
        assert row['solver_fault_reward']==0
        row['costs']=sum(row[k] for k in TERMS[:3])
        row['undiscounted_terms']=sum(row[k] for k in TERMS)
    return dict(event_file=digest(f),log=digest(log),windows=result)


def outcomes(flags,length):
    assert flags.shape==(*length.shape,5) and np.isin(flags,[0,1]).all()
    bad=flags[...,:3].any(axis=-1)
    assembled=flags[...,3]==1
    failed=~assembled&~bad
    assert (flags[...,4][failed]==1).all() and (length[failed]==375).all()
    assert (length>=1).all() and (length<=375).all()
    label=bad.astype(int)+2*failed.astype(int)
    return label,assembled


def counts(x):
    return np.bincount(x.reshape(-1),minlength=3).tolist()


def transition(x,y):
    table=np.bincount((3*x+y).reshape(-1),minlength=9).reshape(3,3)
    assert table.sum(1).tolist()==counts(x) and table.sum(0).tolist()==counts(y)
    return table.tolist()


def time_summary(x):
    return dict(mean=float(x.mean()),quantiles=np.percentile(x,[10,25,50,75,90,95,99]).tolist())


def block(label,length,assembly,slots):
    """Time by task on a fixed common-success subset and counts on the entire panel."""
    assert label.shape==length.shape==assembly.shape==(2,5,*slots.shape)
    common=(label==0).all((0,1))
    assert int(common.sum())>0
    total=common.size
    result=dict(trials=total,always_clean=int(common.sum()))
    slow=[]
    for k,arm in enumerate(('ordinary','split')):
        x=label[k]
        t=length[k]
        flags=assembly[k]
        to=(x[0]==0)&(x[-1]==2)
        slow.append(to)
        series=[]
        for i,(c,n,f) in enumerate(zip(x,t,flags,strict=True)):
            series.append(dict(end=55000+i*1000,outcomes=counts(c),common=time_summary(n[common]),
                by_step={str(h):int(((c==0)&(n<=h)).sum()) for h in (50,100,150,200,300,350,375)},
                discounted_assembly=float(np.mean(f*.995**(n-1))),
                capped_cost=float(np.where(c==0,n,375).mean())))
        delta=t[-1][common]-t[0][common]
        result[arm]=dict(series=series,net_time=time_summary(delta),
              later=int((delta>0).sum()),earlier=int((delta<0).sum()),
              endpoint=transition(x[0],x[-1]),adjacent=[transition(a,b) for a,b in zip(x,x[1:])],
              new_timeout_slots=len(np.unique(slots[to])),
              recovered_timeout_slots=len(np.unique(slots[(x[0]==2)&(x[-1]==0)])),
              previous_success_time=time_summary(t[0][to]) if to.any() else None,
              new_timeout_early=int((to&(t[0]<=100)).sum()))
    a,b=slow
    result.update(both_new_timeout=int((a&b).sum()),
                  shared_new_timeout_slots=len(np.intersect1d(slots[a],slots[b])))
    return result


def run(root):
    ref=Path(__file__).with_name('extensionCurve.json')
    assert digest(ref)==LOCK
    curve=json.loads(ref.read_bytes())
    val=curve['reference']
    archive=root/'validation8741'
    assert val['seed']==8741 and digest(archive/'bank.pt')==val['bank']
    keys=[]
    ids=None
    train={}
    summary=[]
    for name,t in (('ordinary','c'),('split','m')):
        stem='Extend'+('Ordinary' if t=='c' else 'Mean')+'S68U5000'
        log=Path(stem+'.log')
        tr=json.loads(Path(stem+'.json').read_bytes())
        assert tr['log']==digest(log) and tr['solver_faults']==0 and tr['entropy']==0.
        train[name]=series(log)
        for i in range(2,7):
            m=t+str(i)
            it=53000+1000*i
            model=verified(log,it,offset=1000)
            k=val['models'][m]
            assert digest(model)==k['sha']==curve['telemetry'][m]['sha']
            raw=archive/(stem+'-'+str(it)+'.json')
            assert digest(raw)==k['record']
            rows=json.loads(raw.read_bytes())['trials']
            assert [r['initial'] for r in rows]==val['initial']
            assert all(r['excluded']==0 and r['sha']==k['sha'] and r['factor']==.9 for r in rows)
            slot=batch([r['slots'] for r in rows])
            if ids is None:
                ids=slot
            assert np.array_equal(ids,slot)
            length=batch([r['length'] for r in rows])
            flags=np.array([r['outcome'] for r in rows]).reshape(8,5,512,5).transpose(1,0,2,3).reshape(5,4096,5)
            z,assembly=outcomes(flags,length)
            assert [(z==x).sum(1).tolist() for x in range(3)]==[k[i] for i in ('by_task','safety','timeout')]
            keys.append((z,length,assembly))
            window=tr['intervals'][i-2]
            assert window['steps']==262144000
            train[name]['windows'][i-2].update(both_steps=window['steps'],both_done=window['done'],
                both_unsafe=window['safety'],both_timeout=window['timeout'])
            a=np.sum([r['action_tail']['actual'] for r in rows],axis=0)
            assert a[-1]==k['over_cap'] and a.shape==(8,)
            summary.append(dict(key=m,sha=k['sha'],record=k['record'],actions=int(length.sum()),
                    over=a.tolist(),joint7=float(a[6]/length.sum()),any_joint=float(a[7]/length.sum()),
                    arm_std=curve['telemetry'][m]['arm_std']))
    x=[np.stack(v).reshape(2,5,5,4096) for v in zip(*keys)]
    by={name:block(*[v[:,:,j] for v in x],ids[j]) for j,name in enumerate(TASKS)}
    full=block(*x,ids)
    assert sum(k['always_clean'] for k in by.values())==full['always_clean']
    for a in ('ordinary','split'):
        assert np.sum([k[a]['endpoint'] for k in by.values()],axis=0).tolist()==full[a]['endpoint']
    return dict(curve=LOCK,labels=LABELS,quantiles=[10,25,50,75,90,95,99],
                validation=full,by_task=by,actions=summary,training=train)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

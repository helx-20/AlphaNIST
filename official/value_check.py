"""Check failure-cost critic estimates on held-out, action-capped trajectories."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np

from value_probe import AGES
from five import TASKS
from five_report import summarize


def auc(y,q):
    """Failure above success, exact half credit for tied forecast values."""
    good=np.sort(q[~y])
    bad=q[y]
    if not len(good) or not len(bad):
        return None
    lo,hi=(np.searchsorted(good,bad,side) for side in ('left','right'))
    return float((lo+hi).mean()/(2*len(good)))


def score(q,y):
    """Raw negative value estimates. Clip only for a separate Brier score."""
    assert y.dtype==np.bool_ and q.shape==y.shape and q.ndim==1 and len(q)
    assert np.isfinite(q).all()
    base=float(y.mean())
    mse=float(np.mean((q-y)**2))
    brier=float(np.mean((q.clip(0,1)-y)**2))
    constant=base*(1-base)
    return dict(n=len(q),failures=int(y.sum()),rate=base,mean=float(q.mean()),
                below=int((q<0).sum()),above=int((q>1).sum()),bias=float(q.mean()-base),
                rmse=mse**.5,brier=brier,constant_brier=constant,
                skill=1-brier/constant if constant else None,auc=auc(y,q))


def arrays(rows,age):
    """Only trials still active before taking action age+1 contribute."""
    groups=[]
    for r in rows:
        assert tuple(r['critic_by_age'])==tuple(map(str,AGES))
        v=np.asarray(r['critic_by_age'][str(age)],float)
        steps=np.asarray(r['length'],int)
        flags=np.asarray(r['outcome'],int)
        assert r['flags']==['abnormal','assembly_contact_force','oob','success','time_out']
        assert flags.shape==(len(steps),5) and np.isin(flags,[0,1]).all()
        assert steps.shape==(2560,) and steps.min()>=1 and steps.max()<=375
        assert flags.any(1).all() and np.isfinite(v).all()
        clean=(flags[:,3]==1)&~flags[:,:3].any(1)
        take=steps>age
        task=np.arange(len(steps))//512
        assert v.shape==(int(take.sum()),)
        groups.append((-v,task[take],steps[take],clean[take]))
    return tuple(np.concatenate(parts) for parts in zip(*groups,strict=True))


def summary(q,steps,clean):
    """14 s and 15 s use the same trajectories. Safety takes precedence."""
    y350=~clean|(steps>350)
    y375=~clean
    late=int((y350&~y375).sum())
    assert late==int((clean&(steps>350)).sum())
    return dict(through_350=score(q,y350),through_375=score(q,y375),late=late)


def ranked_bins(q,steps,clean):
    """Pool the five equally represented tasks. Never separate equal estimates."""
    assert len(q)>=10
    cuts=np.sort(q)[(np.arange(1,10)*len(q)+9)//10-1]
    label=np.searchsorted(cuts,q,side='left')
    bins=[]
    for i in np.unique(label):
        m=label==i
        bins.append(dict(order=int(i)+1,low=float(q[m].min()),high=float(q[m].max()),
                         **summary(q[m],steps[m],clean[m])))
    assert sum(t['through_350']['n'] for t in bins)==len(q)
    assert sum(t['late'] for t in bins)==int((clean&(steps>350)).sum())
    return bins


def check_table(rows,ref):
    ages={}
    start=None
    for age in AGES:
        q,task,steps,clean=arrays(rows,age)
        assert q.size and (steps>age).all()
        if not age:
            assert np.bincount(task).tolist()==[4096]*5
            start=(task,steps,clean)
        else:
            mask=start[1]>age
            for a,b in zip(start,(task,steps,clean),strict=True):
                assert np.array_equal(a[mask],b)
        by_task={}
        for i,name in enumerate(TASKS):
            m=task==i
            if m.any():
                by_task[name]=summary(q[m],steps[m],clean[m])
        totals=summary(q,steps,clean)
        for j in ('through_350','through_375'):
            for field in ('n','failures'):
                assert sum(v[j][field] for v in by_task.values())==totals[j][field]
        ages[str(age)]=dict(all=totals,tasks=by_task)
        if not age:
            bins=ranked_bins(q,steps,clean)
            for k,v in [('all',totals),*by_task.items()]:
                counts=(ref['all'] if k=='all' else ref['tasks'][k])['clean_through']
                for end in (350,375):
                    t=v[f'through_{end}']
                    assert t['n']-t['failures']==counts[str(end)]
    return dict(ages=ages,start_bins=bins)


def run(bank,report):
    assert sha256((bank/'bank.pt').read_bytes()).hexdigest()==report['bank']
    assert list(report['training']) in (['control'],['control','tree'])
    out={}
    for arm,r in report['training'].items():
        key=report['keys'][arm]
        assert r['objective']['total']['faults']==0
        assert r['model']==report['stats'][key]['sha']
        path=bank/(key+'.json')
        blob=path.read_bytes()
        data=json.loads(blob)
        assert data['bank']==report['bank'] and data['horizon_steps']==375
        rows=data['trials']
        assert data['quick_per_task']==4096 and len(rows)==8
        assert list(data['info']['tasks'])==list(TASKS)
        for j,row in enumerate(rows):
            assert row['sha']==r['model'] and row['seed']==8741+j and row['factor']==.9
            assert row['lane']==list(range(2560)) and row['excluded']==0
        stats=report['stats'][key]
        src=summarize(data)
        assert all(stats[k]==v for k,v in src.items())
        result=check_table(rows,report['completion']['models'][arm])
        out[arm]=dict(sha=r['model'],validation_sha=sha256(blob).hexdigest(),**result)
    return dict(bank=report['bank'],models=out)


if __name__=='__main__':
    d=run(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()))
    print(json.dumps(d,indent=2,allow_nan=False))

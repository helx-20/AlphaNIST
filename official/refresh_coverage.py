"""Compare failed starts, their descendants and PPO coefficients across both refreshes."""
import json
import math
from pathlib import Path
import sys

import numpy as np

from light_report import N, billing, summarize_bills
from refresh_training import NAMES, blocks
from state_risk import digest, load


TICKS=5000*32
BOUNDARIES={'pre':(0,1000),'first':(1000,3000),'second':(3000,5000),'post':(1000,5000)}


def agree(a,b):
    assert set(a)==set(b)
    for k,v in a.items():
        if isinstance(v,dict):
            agree(v,b[k])
        elif isinstance(v,float):
            assert math.isclose(v,b[k],rel_tol=1.e-11,abs_tol=1.e-9),(k,v,b[k])
        else:
            assert v==b[k],(k,v,b[k])


def ledger(root,record):
    folder=root/'target20'/'search'/record['stem']
    parts=[]
    tasks=[]
    mode=record['arm']
    for rank,proof in enumerate(record['ranks']):
        seed=68+rank
        prefix=f'{mode}-{seed}.pt'
        cat=folder/f'catalog-{66+rank}.pt'
        collect=folder/prefix
        coverage=folder/('coverage-'+prefix)
        assert proof['seed']==seed and proof['bank']==digest(cat)
        assert proof['record']==digest(collect) and proof['coverage']==digest(coverage)
        data=load(collect)
        assert data['mode']==mode and data['ticks']==TICKS and data['seed']==seed
        assert data['bank']==proof['bank'] and data['initial']==proof['initial']
        c=load(cat)['cells'].numpy()
        assert c.shape==(8192,) and np.array_equal(c,data['slots']['cells'].numpy())
        tasks.append(c.astype(int)%5)
        parts.append(billing(load(coverage),rank,TICKS,mode,data['slots']))
    rows=np.concatenate(parts)
    agree(summarize_bills(rows),record['coefficients'])
    tasks=np.concatenate(tasks)[rows[:,2].astype(int)]
    tick=rows[:,0].astype(np.int64)//N
    born=rows[:,1].astype(np.int64)//N%(TICKS+1)
    age=tick-born+1
    assert (age>=1).all() and (age<=350).all() and (age[rows[:,3]==0]==350).all()
    for i,v in enumerate(record['intervals']):
        use=tick//32000==i
        agree(summarize_bills(rows[use]),v['coefficients'])
        for task,(_,n,clean,safety,_) in enumerate(v['task_counts']):
            which=use&(tasks==task)
            assert int(which.sum())==n-clean and rows[which,3].sum()==safety
    return rows,tasks,tick,born


def multiplicity(rows):
    """Partition the path count as one per failed start plus further failed descendants."""
    root=rows[:,1].astype(np.int64)
    _,counts=np.unique(root,return_counts=True)
    assert len(counts) and counts.max()<=4
    sizes=np.bincount(counts,minlength=5)[1:]
    distinct=int(sizes.sum())
    repeated=int(sizes@np.arange(4))
    assert distinct+repeated==len(rows)
    return dict(one_to_four=sizes.tolist(),starts=distinct,extra=repeated)


def panel(rows,tasks,tick,born,begin,end):
    keep=(tick>=32*begin)&(tick<32*end)
    a=rows[keep]
    task=tasks[keep]
    s=a[:,3]==1
    fresh=born[keep]>=32*begin
    all_causes=summarize_bills(a)
    failure=multiplicity(a[s])
    assert all_causes['safety']['roots']==failure['starts']
    by_task=[]
    for i in range(5):
        z=a[(task==i)&s]
        if not len(z):
            by_task.append(dict(task=i,events=0,roots=0,slots=0,extra=0))
        else:
            q=multiplicity(z)
            by_task.append(dict(task=i,events=len(z),roots=q['starts'],
                                slots=len(np.unique(z[:,2])),extra=q['extra']))
    for k in ('events','roots','slots'):
        assert sum(z[k] for z in by_task)==all_causes['safety'][k]
    crossed=s&~fresh
    return dict(first_update_excluded=54000+begin,last_update_included=54000+end,
                coefficients=all_causes,safety=failure,by_task=by_task,
                safety_started_earlier=int(crossed.sum()),safety_started_here=multiplicity(a[s&fresh]))


def compare(a,b):
    x=a['coefficients']['safety']
    y=b['coefficients']['safety']
    diff={k:y[k]-x[k] for k in ('events','roots','slots','root_ess','mass')}
    diff['extra']=b['safety']['extra']-a['safety']['extra']
    assert diff['events']==diff['roots']+diff['extra']
    diff['by_task']=[{k:v[k]-u[k] for k in ('events','roots','slots','extra')}
                     for u,v in zip(a['by_task'],b['by_task'],strict=True)]
    return diff


def run(root):
    path=Path('refreshTraining54.json')
    report=json.loads(path.read_bytes())
    out={}
    for group,name in NAMES.items():
        source=Path(name+'.json')
        ref=report['training'][group]
        assert digest(source)==ref['training'] and digest(Path(name+'.log'))==ref['log']
        record=json.loads(source.read_bytes())
        assert record['stem']==name and record['log']==ref['log']
        check=blocks(record)
        agree(check,{k:ref[k] for k in check})
        full=ledger(root,record)
        result={}
        for key,(u,v) in BOUNDARIES.items():
            q=panel(*full,u,v)
            for cause,field in (('any','failed'),('safety','safety'),('timeout','timeout')):
                assert q['coefficients'][cause]['events']==ref[key][field]
            result[key]=q
        out[group]=result
    diff={k:compare(out['fixed'][k],out['fresh'][k]) for k in BOUNDARIES}
    return dict(training=digest(path),arms=out,change_in_safety=diff)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

"""Select a single threshold across tasks using validation results only."""
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
import torch

from route_tables import VALID,DEV,CONFIRM,policies
from route_run import PARTITION
from route_evidence import read,grid as rebuild_grid
from state_risk import digest


def macro(by_task):
    assert len(by_task)==5
    return sum(Fraction(int(row[0]),int(sum(row))) for row in by_task)/5


def choose(rows):
    """Maximize equal-task success, then minimize the measured fraction of new actions."""
    assert len(rows)>0
    def key(d):
        assert 0<=d['new']<=d['actions'] and d['actions']>0
        return macro(d['by_task']),-Fraction(d['new'],d['actions']),d['level']
    return max(rows,key=key)


def start_sweep(score,task,old,new,old_length,new_length):
    """Group equal float32 values. Use the next distinct, excluded score as the threshold."""
    n=len(score)
    assert n>0 and score.shape==(n,) and score.dtype==np.float32
    assert np.isfinite(score).all() and 0<=score.min()<=score.max()<=1
    assert all(v.shape==(n,) and v.dtype.kind in 'iu' for v in (task,old,new,old_length,new_length))
    assert np.isin(task,np.arange(5)).all() and min(np.bincount(task,minlength=5))>0
    assert np.isin(old,(0,1,2)).all() and np.isin(new,(0,1,2)).all()
    assert min(old_length.min(),new_length.min())>0 and max(old_length.max(),new_length.max())<=375
    order=np.argsort(-score,kind='stable')
    x=score[order]
    cut=np.flatnonzero(np.diff(x)!=0)+1
    counts=np.bincount(task,minlength=5)
    base=np.bincount(task[old==0],minlength=5)
    change=(new==0).astype(int)-(old==0).astype(int)
    cumul=np.stack([np.cumsum(np.where(task==k,change,0)[order])[cut-1] for k in range(5)],1)
    # Work with exact rational comparisons even if some episodes were excluded.
    denominator=int(np.prod(counts.astype(object)))
    coeff=np.array([denominator//int(d) for d in counts],dtype=object)
    gain=cumul.astype(object)@coeff
    def summary(level):
        use=score>level
        outcome=np.where(use,new,old)
        num=int(use.sum())
        assert num in (0,n) or num in cut
        a=np.bincount(3*task.astype(int)+outcome,minlength=15).reshape(5,3)
        return dict(level=float(level),n=num,selected=num/n,by_task=a.tolist(),
                    success=int(a[:,0].sum()),macro=float(macro(a)),new=int(new_length[use].sum()),
                    actions=int(np.where(use,new_length,old_length).sum()))
    extremes=[summary(1.),summary(-1.)]
    if len(cut):
        i=int(np.argmax(gain))
        s=summary(float(x[cut[i]]))
        assert s['n']==cut[i] and s['by_task']==summary(float(np.float32(s['level'])))['by_task']
        assert np.array_equal(np.asarray(s['by_task'])[:,0],base+cumul[i])
        assert macro(s['by_task'])-macro(extremes[0]['by_task'])==Fraction(int(gain[i]),5*denominator)
    else:
        s=None
    return dict(eligible=len(cut),interior=s,old=extremes[0],new=extremes[1],
                decision=choose(extremes+([s] if s else [])))


def same(a,b):
    """Match physical starts and pre-decision scores before combining either outcome."""
    (ar,x),(br,y)=a,b
    assert ar['initial']==br['initial']
    for key in ('old','risk','bank','seed','split','source'):
        assert ar['spec'][key]==br['spec'][key]
    ids,i,j=np.intersect1d(x['lane'],y['lane'],assume_unique=True,return_indices=True)
    for key in ('slot','task','start'):
        assert np.array_equal(x[key][i],y[key][j]),key
    assert len(ids)>0
    return i,j


def baseline(root,seed):
    out=read(root,'poolplain55','step',1.,seed)
    assert out[0]['routing']['new']==0 and not out[0]['routing']['switches']
    return out


def direct(root,name,seed):
    r=read(root,name,'step',-1.,seed)
    s=r[0]['routing']
    assert s['new']==s['actions'] and not s['switches']
    return r


def start(root,name):
    records=[]
    columns=[]
    for seed in DEV:
        a,b=baseline(root,seed),direct(root,name,seed)
        i,j=same(a,b)
        ar,x=a
        br,y=b
        assert ar['spec']['seed']==br['spec']['seed']==seed
        records.append(dict(seed=seed,old=ar['record'],new=br['record'],common=len(i)))
        columns.append([x['start'][i],x['task'][i],x['y'][i],y['y'][j],x['length'][i],y['length'][j]])
    s=start_sweep(*(np.concatenate(c) for c in zip(*columns,strict=True)))
    assert s['interior'] is not None
    return dict(proof=policies(root,name)[2],tables=PARTITION,sources=records,level=s['interior']['level'],**s)


def panel(rows):
    assert rows and len({r['spec']['seed'] for r in rows})==len(rows)
    assert len({(r['spec']['key'],r['spec']['level'],r['spec']['mode']) for r in rows})==1
    assert all(r['spec']['kind']=='validation' and r['spec']['seed'] in VALID for r in rows)
    counts=np.sum([r['by_task'] for r in rows],0)
    assert counts.sum()==sum(v['valid'] for v in rows)
    how=lambda k:sum(r['routing'][k] for r in rows)
    return dict(level=rows[0]['spec']['level'],mode=rows[0]['spec']['mode'],
                by_task=counts.tolist(),macro=float(macro(counts)),success=int(counts[:,0].sum()),
                actions=how('actions'),new=how('new'),switched=how('changed'),
                total=int(counts.sum()),excluded=sum(r['excluded'] for r in rows),
                records=[r['record'] for r in rows],successes=[r['success'] for r in rows])


def mixed(root,name,mode,level,seed,endpoints):
    a,b=endpoints
    current=read(root,name,mode,level,seed)
    assert current[0]['spec']['GRID64']==digest(Path('routeGrid64.json'))
    if mode=='start':
        assert current[0]['spec']['START64']==digest(Path(f'routeStart64-{name}.json'))
    same(a,current)
    same(b,current)
    return current[0]


def checked_grid(root,path,rebuild=rebuild_grid):
    d=json.loads(path.read_bytes())
    assert d==rebuild(root), 'Thresholds or old-policy sources changed'
    return d


def screen(root,name):
    assert name.endswith('59')
    grid=Path('routeGrid64.json')
    table=checked_grid(root,grid)
    assert tuple(table['validation'])==DEV and table['tables']==PARTITION
    ends={k:(baseline(root,k),direct(root,name,k)) for k in DEV}
    assert [a[0] for a,b in ends.values()]==table['results']
    for a,b in ends.values():
        same(a,b)
    base=[panel([x[j][0] for x in ends.values()]) for j in (0,1)]
    trials=[]
    for lev in table['levels']:
        rows=[mixed(root,name,'step',lev,k,v) for k,v in ends.items()]
        trials.append(panel(rows))
    assert len(trials)==6
    interior=choose(trials)
    return dict(tables=PARTITION,grid=digest(grid),validation=list(DEV),proof=policies(root,name)[2],
                candidates=trials,endpoints=base,interior=interior,decision=choose(base+[interior]))


def lock(root,name):
    a=Path(f'routeStart64-{name}.json')
    b=Path(f'routeScreen64-{name}.json')
    first=json.loads(a.read_bytes())
    step=json.loads(b.read_bytes())
    assert first==start(root,name) and step==screen(root,name)
    assert first['proof']==step['proof']
    result=dict(tables=PARTITION,validation=list(VALID),proof=first['proof'],start=digest(a),step=digest(b),
                grid=step['grid'],reports={},interior={},decision={})
    items={'start':first['level'],'step':step['interior']['level']}
    for k in VALID:
        z=baseline(root,k),direct(root,name,k)
        same(*z)
        results={'old':z[0][0],'new':z[1][0]}
        for mode,level in items.items():
            results[mode]=mixed(root,name,mode,level,k,z)
        result['reports'][str(k)]=results
    for stage,seeds in [('early',DEV),('confirm',CONFIRM),('pooled',tuple(VALID))]:
        data={m:panel([result['reports'][str(k)][m] for k in seeds]) for m in ('old','new','start','step')}
        result[stage]=data
    assert result['early']['step']==step['interior']
    for mode in items:
        result['interior'][mode]=result['pooled'][mode]
        def best(group):
            return choose([result[group][m] for m in ('old','new',mode)])
        # These choices use validation only. Each interior policy has already been fixed on the first two tables.
        result['decision'][mode]=best('pooled')
    return result


if __name__=='__main__':
    assert len(sys.argv)==4
    torch.set_num_threads(2)
    fun={'start':start,'screen':screen,'lock':lock}[sys.argv[2]]
    print(json.dumps(fun(Path(sys.argv[1]),sys.argv[3]),indent=2,allow_nan=False))

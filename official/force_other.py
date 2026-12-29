"""Hold out each individual evaluation trial from its start-point history. Never feeds training."""
from pathlib import Path
import json,sys
import numpy as np
from dense_stage_note import read
from search_scoring import batch
from fixed_five import TASKS
from force_panel import (at,report,digest,BASE,FLAGS,ENDS,types,BANKS,CODES,counts,
                         check_slots,AGES)
from hundred_panel import at as legacy

GROUPS=('other_force','other_nonforce_failure','other_clean','one')
PAIRS=(('M','C'),('MR','CR'))
REFERENCE=('P','M','MR')


def leaveout(outcome,slot):
    """One bank and one task. A different trial may have a different label at the same slot."""
    assert outcome.shape==slot.shape and outcome.ndim==1 and np.isin(outcome,range(6)).all()
    assert slot.dtype.kind in 'iu' and (slot>=0).all()
    _,i,n=np.unique(slot,return_inverse=True,return_counts=True)
    force=(outcome>=1)&(outcome<=3)
    failed=outcome>0
    earlier=np.bincount(i[force],minlength=len(n))[i]-force
    other=np.bincount(i[failed],minlength=len(n))[i]-failed
    assert np.all((0<=earlier)&(earlier<=other)&(other<n[i]))
    return np.select([earlier>0,other>0,n[i]>1],[0,1,2],3),n[i]


def load(root,d,name):
    outcomes,slots=[],[]
    for (seed,h),r in zip(BANKS.items(),d['records'],strict=True):
        assert seed==r['seed'] and h==r['bank']
        row=r['models'][name]
        t=read(root/'fiveBanks'/str(seed)/(name+'.json'),row['record'])
        assert t['bank']==h and t['quick_per_task']==4096 and t['horizon_steps']==375
        frames=t['trials']
        assert len(frames)==8
        for i,b in enumerate(frames):
            assert b['flags']==FLAGS and b['lane']==list(range(2560))
            assert b['factor']==.9 and b['excluded']==0 and b['sha']==row['sha']
            assert b['task']==[b['names'].index(k) for k in TASKS for _ in range(512)]
            assert b['seed']==seed+i and b['initial']==r['initial'][i]
        y=batch(types(np.asarray([b['outcome'] for b in frames]),np.asarray([b['length'] for b in frames])))
        for label,mask in [('by_task',y==0),('safety',(y>=1)&(y<=4)),('timeout',y==5)]:
            assert mask.sum(1).tolist()==row[label]
        outcomes.append(y)
        slots.append(batch([b['slots'] for b in frames]))
    slots=np.stack(slots)
    check_slots(slots)
    y=np.stack(outcomes)
    assert (y==0).sum()==d['totals'][name]['success']
    return y,slots


def histogram(g,x,y=None):
    """Rows are task by held-out group. For pairs the axes are old outcome then new."""
    n=6 if y is None else 36
    vals=g*n+(x if y is None else x*6+y)
    shape=(4,6) if y is None else (4,6,6)
    return np.stack([np.bincount(row.ravel(),minlength=4*n).reshape(shape) for row in vals.swapaxes(0,1)])


def standardized(g,multiplicity,y):
    """Expected count at each group's actual mix of bank, task and number of repeats."""
    assert g.shape==multiplicity.shape==y.shape and g.ndim==3
    ans=np.zeros((4,6))
    for labels,n,values in zip(g.reshape(-1,g.shape[-1]),multiplicity.reshape(-1,g.shape[-1]),
                               y.reshape(-1,g.shape[-1]),strict=True):
        for k in np.unique(n):
            q=n==k
            sizes=np.bincount(labels[q],minlength=4)
            rates=np.bincount(values[q],minlength=6)/q.sum()
            ans+=np.outer(sizes,rates)
    np.testing.assert_allclose(ans.sum(1),np.bincount(g.ravel(),minlength=4))
    np.testing.assert_allclose(ans.sum(0),np.bincount(y.ravel(),minlength=6))
    return ans


def compute(root,k):
    assert k in (84,88,92)
    refs={}
    def get(f):
        d=report(f)
        refs[f]=digest(Path(f))
        return d
    base=get('hundredPoint85.json')
    initial,ix=load(root,base,BASE)
    g,n=np.empty_like(ix),np.empty_like(ix)
    for b,t in np.ndindex(5,5):
        g[b,t],n[b,t]=leaveout(initial[b,t],ix[b,t])
    assert sum(len(np.unique(row)) for bank in ix for row in bank)==37530
    anchor=histogram(g,initial)
    den=anchor.sum((0,2))
    assert den.sum()==102400 and den[3]==8383
    rows={}
    stop=92 if k==84 else k
    arms=REFERENCE if k==84 else CODES
    for age in AGES:
        if age>stop or (k>84 and age<=k-4):
            continue
        file=('hundred' if k==84 else 'force')+f'Point{age}.json'
        d=get(file)
        assert d['at']==age*1000 and d['training'][BASE]==base['training'][BASE]
        assert d['order']==[BASE,*[at(age,m)[0] for m in arms]]
        models={}
        tables={}
        expected={}
        for m in arms:
            name=at(age,m)[0]
            if m in REFERENCE:
                assert name==legacy(age,m)[0]
            y,idx=load(root,d,name)
            np.testing.assert_array_equal(ix,idx)
            table=histogram(g,y)
            np.testing.assert_array_equal(table.sum(-1),anchor.sum(-1))
            np.testing.assert_array_equal(table.sum(1).T,counts(y))
            if k>84:
                assert counts(y).tolist()==d['reasons']['counts'][m]
            tables[m]=table
            models[m]=y
            expected[m]=standardized(g,n,y).tolist()
        paired={}
        if k>84:
            for a,b in PAIRS:
                z=histogram(g,models[a],models[b])
                np.testing.assert_array_equal(z.sum(-1),tables[a])
                np.testing.assert_array_equal(z.sum(-2),tables[b])
                key=a+'_to_'+b
                assert z.sum(1).tolist()==d['reasons']['transfers'][key]
                paired[key]=z.tolist()
        rows[age]=dict(tables={m:t.tolist() for m,t in tables.items()},expected=expected,paired=paired)
    assert len(rows)==(8 if k==84 else 4)
    return dict(end=k,inputs=refs,groups=GROUPS,types=ENDS,tasks=TASKS,counts=den.tolist(),
                anchor=anchor.tolist(),expected=standardized(g,n,initial).tolist(),rows=rows)


if __name__=='__main__':
    print(json.dumps(compute(Path(sys.argv[1]),int(sys.argv[2])),allow_nan=False,separators=(',',':')))

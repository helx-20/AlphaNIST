"""Failure overlap in existing aligned trials. No training inputs or policy selection."""
from pathlib import Path
from itertools import product
import sys,json
import numpy as np

GROUPS=('P','M','MR')


def count(fail,slot):
    """One bank and task. Rows are fixed lanes, axes are time and model."""
    assert fail.shape==(len(slot),fail.shape[1],3) and fail.shape[1] in (1,4)
    assert np.isin(fail,[0,1]).all() and slot.ndim==1 and slot.dtype.kind in 'iu'
    q=fail.astype(np.int64)
    keys,ix,n=np.unique(slot,return_inverse=True,return_counts=True)
    counts=np.zeros((len(n),q.shape[1],3),dtype=np.int64)
    np.add.at(counts,ix,q)
    # Every slot at one checkpoint contains exactly the same trials for all methods.
    joint=q.all(2)
    shared=np.zeros(counts.shape[:2],dtype=np.int64)
    np.add.at(shared,ix,joint)
    lo=np.maximum(0,counts.sum(-1)-2*n[:,None])
    expectation=np.prod(counts.astype(np.float64),axis=-1)/n[:,None]**2
    point=counts.min(2)
    stable=counts.sum(1).min(1)
    assert np.all(lo<=shared) and np.all(shared<=point)
    assert np.all(lo-1.e-10<=expectation) and np.all(expectation<=point+1.e-10)
    assert np.all(point.sum(1)<=stable) and np.all(stable<=n*q.shape[1])
    one=n==1
    assert np.array_equal(shared[one],point[one]) and np.array_equal(shared[one],expectation[one])
    all_results=q@np.array([4,2,1],dtype=np.int64)
    patterns=np.stack([np.bincount(row,minlength=8) for row in all_results.T])
    matrix=np.array(list(product(range(2),repeat=3)))
    assert np.array_equal(patterns@matrix,q.sum(0))
    assert np.array_equal(patterns[:,7],shared.sum(0))
    assert np.array_equal(counts.sum(0),q.sum(0))
    by=dict(hist=patterns,loss=q.sum(0),common=shared.sum(0),common_one=shared[one].sum(0),
            shuffled=expectation.sum(0),minimum=lo.sum(0),per_slot=point.sum(0),
            fixed=stable.sum(),fixed_one=stable[one].sum(),slots=len(keys),single=one.sum(),
            again=np.bincount(joint.sum(1),minlength=1+q.shape[1]))
    return {k:np.asarray(v).tolist() for k,v in by.items()}


def pool(rows):
    assert rows and all(set(x)==set(rows[0]) for x in rows)
    w={k:np.sum([x[k] for x in rows],axis=0) for k in rows[0]}
    assert w['common'].sum()<=w['per_slot'].sum()<=w['fixed']<=w['loss'].sum(0).min()
    assert np.arange(len(w['again']))@w['again']==w['common'].sum()
    assert np.all(w['hist'].sum(1)==w['again'].sum())
    return {k:v.tolist() for k,v in w.items()}


def evaluate(root,end,scaled):
    from hundred_stats import WINDOWS
    from hundred_panel import CODES,BASE,at
    from hundred_partner import SCALED
    from return_times import files,digest,verify,check_slots
    assert GROUPS==tuple(CODES) and end in (88,92,100)
    ages=(end,) if scaled else next(a for a in WINDOWS.values() if a[-1]==end)
    ix=None
    arrays=[]
    refs={}
    for a in ages:
        if scaled:
            f,p,names=SCALED[a]
            labels=[p+m+str(a) for m in names]
            file=Path(f+'.json')
        else:
            file=Path(f'hundredPoint{a}.json')
            labels=[at(a,m)[0] for m in GROUPS]
        refs[file.name]=digest(file)
        raw=json.loads(file.read_bytes())
        verify(raw)
        if scaled:
            assert raw['scale']==.6 and all(k in raw['order'] for k in labels)
        else:
            assert raw['order']==[BASE,*labels] and raw['at']==a*1000
        fail=[]
        for key in labels:
            y,u=files(root,raw,key)
            check_slots(u)
            if ix is None:
                ix=u
            np.testing.assert_array_equal(ix,u)
            assert (y==0).sum()==raw['totals'][key]['success']
            fail.append(y!=0)
        arrays.append(np.stack(fail,-1))
    joint=np.stack(arrays,-2)
    assert joint.shape==(5,5,4096,len(ages),3)
    cells=[[count(batch,slot) for batch,slot in zip(bank,where,strict=True)]
           for bank,where in zip(joint,ix,strict=True)]
    task=[pool(list(items)) for items in zip(*cells,strict=True)]
    all_rows=pool(task)
    assert all_rows['slots']==37530 and all_rows['single']==8383
    task_limit=int(sum(np.sum(v['loss'],axis=0).min() for v in task))
    single_limit=int(np.sum(all_rows['loss'],axis=0).min())
    assert all_rows['fixed']<=task_limit<=single_limit
    return dict(end=end,scale=.6 if scaled else 1,groups=GROUPS,ages=ages,inputs=refs,
                trials=ix.size,per_task=task,together=all_rows,one_per_task=task_limit,
                one_for_all=single_limit)


if __name__=='__main__':
    r,a,s=sys.argv[1:]
    assert s in ('0','1')
    print(json.dumps(evaluate(Path(r),int(a),s=='1'),indent=2,allow_nan=False))

"""How much of the same-slot oracle gap survives withholding the target lane?
Exploratory counts only. No per-trial prediction or slot list is saved.
"""
import sys,json
from itertools import permutations
from pathlib import Path
import numpy as np

GROUPS=('P','M','MR')
ORDERS=tuple(permutations(range(3)))
BANDS=('singleton','tie3','tie2','unique')


def score(fail,slot):
    """One time, noise, bank and task. All three labels of a lane are hidden together."""
    assert slot.ndim==1 and slot.dtype.kind in 'iu' and len(slot)>0
    assert fail.shape==(len(slot),3) and np.isin(fail,[0,1]).all()
    y=np.asarray(fail,dtype=np.int64)
    _,ix,n=np.unique(slot,return_inverse=True,return_counts=True)
    full=np.zeros((len(n),3),dtype=np.int64)
    np.add.at(full,ix,y)
    other=full[ix]-y
    assert (other>=0).all() and (other<n[ix,None]).all()
    choose=other==other.min(1,keepdims=True)
    k=choose.sum(1)
    # Count the expected number of failures in sixths. One uniform priority
    # permutation, fixed across the panel, yields the same mean as uniform ties.
    expected=(choose*y).sum(1)*(6//k)
    full_best=full==full.min(1,keepdims=True)
    hindsight=(full_best[ix]*y).sum(1)*(6//full_best[ix].sum(1))
    # Removing one label can only promote a group that failed on that lane.
    assert (expected>=hindsight).all() and hindsight.sum()==6*full.min(1).sum()
    rules=[]
    for order in ORDERS:
        picked=np.asarray(order)[choose[:,order].argmax(1)]
        rules.append(y[np.arange(len(y)),picked])
    rules=np.stack(rules,axis=1)
    assert np.array_equal(rules.sum(1),expected)
    band=np.where(n[ix]==1,0,4-k)
    assert np.isin(band,range(4)).all()
    rows=[]
    for b in range(4):
        take=band==b
        rows.append(dict(trials=int(take.sum()),fixed=y[take].sum(0).tolist(),
                         priorities=rules[take].sum(0).tolist(),sixths=int(expected[take].sum()),
                         common=int(y[take].all(1).sum()),oracle_sixths=int(hindsight[take].sum())))
    return rows


def pool(rows):
    assert rows and all(set(v)==set(rows[0]) for v in rows)
    r={k:np.sum([v[k] for v in rows],axis=0).tolist() for k in rows[0]}
    assert r['sixths']==sum(r['priorities']) and r['sixths']>=r['oracle_sixths']>=6*r['common']
    return r


def merge(parts):
    by={k:pool(list(v)) for k,v in zip(BANDS,zip(*parts,strict=True),strict=True)}
    by['repeated']=pool([by[k] for k in BANDS[1:]])
    by['all']=pool([by['repeated'],by['singleton']])
    for key in BANDS[:2]:
        t=by[key]
        assert t['sixths']==2*sum(t['fixed'])
    assert len(set(by['unique']['priorities']))==1
    assert by['all']['oracle_sixths']%6==0
    return by


def compute(root,end):
    from return_times import files,digest,verify,check_slots
    from hundred_panel import CODES,BASE,at
    from hundred_partner import SCALED
    assert end in (88,92,100) and tuple(CODES)==GROUPS
    f,p,names=SCALED[end]
    cols={}
    refs={}
    slots=None
    for mode,fn,labels in (
        ('native',f'hundredPoint{end}.json',[at(end,m)[0] for m in GROUPS]),
        ('scaled',f+'.json',[p+m+str(end) for m in names])):
        path=Path(fn)
        refs[fn]=digest(path)
        d=json.loads(path.read_bytes())
        verify(d)
        if mode=='native':
            assert d['order']==[BASE,*labels] and d['at']==end*1000
        else:
            assert d['scale']==.6 and set(labels)<=set(d['order'])
            for a,b in zip(native['records'],d['records'],strict=True):
                assert all(a[k]==b[k] for k in ('bank','seed','initial'))
        rows=[]
        for key in labels:
            y,s=files(root,d,key)
            check_slots(s)
            if slots is None:
                slots=s
            np.testing.assert_array_equal(s,slots)
            assert (y==0).sum()==d['totals'][key]['success']
            rows.append(y!=0)
        if mode=='native':
            native=d
        fail=np.stack(rows,-1)
        assert fail.shape==(5,5,4096,3)
        parts=[[score(yy,u) for yy,u in zip(bank,where,strict=True)]
               for bank,where in zip(fail,slots,strict=True)]
        task=[merge(t) for t in zip(*parts,strict=True)]
        out=merge([r for bank in parts for r in bank])
        assert out['singleton']['trials']==8383 and out['all']['trials']==102400
        assert out['all']['fixed']==fail.sum((0,1,2)).tolist()
        sf=Path(f'hundredFloor{end}'+('n' if mode=='native' else 's')+'.json')
        refs[sf.name]=digest(sf)
        floor=json.loads(sf.read_bytes())
        assert floor['end']==end and floor['ages'][-1]==end and floor['inputs'][fn]==refs[fn]
        for v,w in zip([out,*task],[floor['together'],*floor['per_task']],strict=True):
            assert v['all']['oracle_sixths']==6*w['per_slot'][-1]
            assert v['all']['common']==w['common'][-1]
        cols[mode]=dict(by_task=task,total=out)
    return dict(end=end,trials=slots.size,slots=37530,groups=GROUPS,orders=ORDERS,
                tasks=native['tasks'],inputs=refs,rows=cols)


if __name__=='__main__':
    root,age=sys.argv[1:]
    print(json.dumps(compute(Path(root),int(age)),indent=2,allow_nan=False))

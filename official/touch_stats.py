"""Two registered six-way families. Never count the shared banks twice within either contrast."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import touch_panel as p
from probe_stats import intervals

QUALITIES=('success','two_five_removed','force_removed')
NAMES=tuple('B_'+m+'_'+q for m in p.ARMS[:-1] for q in QUALITIES)


def signs(x):
    assert x.ndim==5 and x.shape[1]==3 and x.shape[3]==5
    assert x.dtype.kind in 'iu' and x.min()>=0 and x.max()<6
    value=np.stack([x==0,x!=2,(x==0)|(x>3)],axis=-1).astype(np.int8)
    z=np.concatenate([value[:,2]-value[:,i] for i in range(2)],axis=-1)
    assert z.shape==(x.shape[0],*x.shape[2:],6)
    return z


def draw(matrix,slots,reps,seed):
    """Sum all same-slot trials, then divide by the drawn trial count within each bank and task."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1] and matrix.shape[1]==5
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    assert np.isfinite(matrix).all() and (np.abs(matrix)<=1).all()
    rng=np.random.default_rng(seed)
    x=np.zeros((reps,matrix.shape[-1]))
    for bank,where in zip(matrix,slots,strict=True):
        for y,key in zip(bank,where,strict=True):
            _,inv,n=np.unique(key,return_inverse=True,return_counts=True)
            sums=np.stack([np.bincount(inv,weights=a) for a in y.T],axis=1)
            for j in range(0,reps,100):
                pick=rng.integers(0,len(n),size=(100,len(n)))
                copies=np.stack([np.bincount(v,minlength=len(n)) for v in pick]).astype(float)
                denom=copies@n
                assert np.array_equal(denom,n[pick].sum(1))
                x[j:j+100]+=(copies@sums)/denom[:,None]
    return x*(100./(len(matrix)*5))


def compare(x,slots,primary,reps=5000):
    banks,ages,seed=(p.BANKS,(88,),1052588) if primary else (p.TWO,p.AGES,1052524)
    assert x.shape==(len(ages),3,len(banks),5,slots.shape[2]) and slots.shape==x.shape[2:]
    matrix=signs(x).mean(0)
    point=matrix.mean((0,1,2))*100
    samples=draw(matrix,slots,reps,seed)
    stats=intervals(dict(zip(NAMES,point,strict=True)),dict(zip(NAMES,samples.T,strict=True)),NAMES)
    positive={m:all(stats['items'][f'B_{m}_{q}']['direction']=='positive' for q in QUALITIES)
              for m in p.ARMS[:-1]}
    return dict(banks=banks,ages=ages,seed=seed,trials_per_point=slots.size,draws=reps,
                clusters=sum(len(np.unique(v)) for bank in slots for v in bank),
                all_positive=positive,**stats)


def run(root):
    refs={}
    paired=[]
    slots=[]
    shas=set()
    fixed={}
    for age in p.AGES:
        filename=Path(f'touchPoint{age}.json')
        assert p.f.digest(filename)==p.f.digest(p.f.HERE/filename.name)
        evidence,x,index=p.collect(root,age)
        assert json.loads(json.dumps(evidence,allow_nan=False))==json.loads(filename.read_bytes())
        refs[filename.name]=p.f.digest(filename)
        for m,d in evidence['training'].items():
            for field in ('copies','parent','first','pilot','initial','receipt','dataset'):
                assert fixed.setdefault((m,field),d[field])==d[field]
            shas.add(d['sha'])
        pick=[p.group(age).index(b) for b in p.TWO]
        paired.append(x[:,pick])
        slots.append(index[pick])
    assert len(shas)==12
    for key in slots[1:]:
        np.testing.assert_array_equal(key,slots[0])
    return dict(inputs=refs,primary=compare(x[None],index,True),
                secondary=compare(np.stack(paired),slots[0],False))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

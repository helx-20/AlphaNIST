"""Counterfactual risk fractions for frozen reset laws on the same future uniform births."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from uniform_budget import CONTROL, TASKS, lengths, moments, rates

LEVELS=tuple(range(7))
FIELDS=['draws','safety','timeout','steps','failure_w','failure_w2','step_w','step_w2',
        'safety_w','safety_w2','timeout_w','timeout_w2']


def mix(q,index):
    """Recover the risk component from a half-uniform law. The base is slot-uniform."""
    assert type(index) is int and index in LEVELS and q.ndim==1
    u=1./len(q)
    assert q.min()>=.5*u and abs(q.sum()-1)<1.e-10
    if index==0:
        return np.full_like(q,u)
    if index==4:
        return q.copy()
    value=u+(index/4.)*(q-u)
    assert np.isfinite(value).all() and value.min()>0 and abs(value.sum()-1)<1.e-10
    assert value.min()>=(1-index/8)*u-1.e-15
    return value


def block(p,q,h,duration):
    w=p*len(p)
    z=w*w/(q*len(p))
    a=moments(p,q,h,duration)
    parts=h[1:]@np.stack([w,z],axis=1)
    np.testing.assert_allclose(parts.sum(0),a[4:6],rtol=1.e-11,atol=1.e-8)
    return np.r_[a,parts.ravel()]


def scale(a,n):
    assert a.shape==(len(FIELDS),) and np.isfinite(a).all() and a.min()>=0
    if n==0:
        assert not a.any()
        return a.copy()
    assert n>0 and a[3]>0
    return a*(n/a[3])


def measure(a,peak):
    assert a.shape==(len(FIELDS),) and np.isfinite(a).all() and a.min()>=0
    x=rates(a[:8])
    np.testing.assert_allclose(a[8:10]+a[10:12],a[4:6],rtol=1.e-11,atol=1.e-8)
    assert np.isfinite(peak) and peak>=1-1.e-12
    ess=[]
    for j,i in ((8,1),(10,2)):
        v,w=a[j:j+2]
        assert (v>0)==(w>0)==(a[i]>0)
        count=v*v/w if w else 0.
        assert count<=a[i]+1.e-6
        ess.append(count*10000/a[3])
    raw=x['per_10k'][:3]
    eff=[x['per_10k'][3],*ess]
    # Failure ESS is nonlinear. It cannot exceed the sum of the two class ESS values.
    assert eff[0]<=sum(ess)+1.e-7
    return dict(totals=a.tolist(),per_10k=raw,ess_per_10k=eff,step_ess=x['step_ess'],
                length=x['length'],max_ratio=peak,survivor_bound=peak*4/3)


def anchor(row,ref):
    np.testing.assert_allclose(row['totals'][:8],ref['totals'],rtol=1.e-11,atol=1.e-8)
    np.testing.assert_allclose([*row['per_10k'],row['ess_per_10k'][0]],ref['per_10k'],rtol=1.e-11)
    np.testing.assert_allclose([row['length'],row['step_ess']],[ref['length'],ref['step_ess']],rtol=1.e-11)


def run(folder,base):
    import torch
    from uniform_transfer import METHODS, SEEDS, WIDTH, inputs, readings, batches
    torch.set_num_threads(2)
    raw=(base/'uniformBudget63.json').read_bytes()
    budget=json.loads(raw)
    txt=(base/'uniformTransfer63.json').read_bytes()
    assert sha256(txt).hexdigest()==budget['source']
    d=json.loads(txt)
    n=d['budget']
    assert n==budget['budget']==5000 and d['control']==CONTROL and d['tasks']==TASKS
    task,_,p,q=inputs(folder)
    common,donors,sources=readings(folder,n,p,q)
    assert sources==d['sources'] and d['size']==len(task)
    times={}
    for s in SEEDS:
        x=common[s][1]
        times[s]=lengths(x['at'],x['finish'],x['where'],WIDTH,n*32)
        assert np.all(times[s][x['where'][x['safety']==0]]==350)
    records={}
    assert METHODS[-1]==CONTROL
    for k,w in d['windows'].items():
        ref=budget['windows'][k]
        cells={m:np.zeros((len(LEVELS),len(FIELDS))) for m in METHODS[:-1]}
        peaks={m:np.zeros(len(LEVELS)) for m in cells}
        tally=np.zeros((3,len(task)),dtype=np.int64)
        for (rec,h),truth,source in zip(batches(common,donors,w['first'],w['last']),
                                        w['periods'],ref['blocks'],strict=True):
            assert rec==truth and all(rec[x]==source[x] for x in ('first','last'))
            tally+=h
            cost=np.zeros(len(task),dtype=np.int64)
            for s,r in zip(SEEDS,rec['ranks'],strict=True):
                assert s==r['seed']
                sl=slice(r['begin'],r['end'])
                duration=times[s][sl]
                assert np.all(duration>0)
                cost+=np.bincount(common[s][1]['slots'][sl],weights=duration,minlength=len(task)).astype(np.int64)
            assert cost.sum()==source['steps']
            for m in cells:
                dist=donors[m][1][rec['versions'][m]]
                for i in LEVELS:
                    law=mix(dist,i)
                    moment=block(p,law,h,cost)
                    if i in (0,4):
                        key=CONTROL if i==0 else m
                        np.testing.assert_allclose(moment[:8],source['moments'][key],rtol=1.e-11,atol=1.e-8)
                    cells[m][i]+=scale(moment,source['steps'])
                    peaks[m][i]=max(peaks[m][i],float((p/law).max()))
        assert sha256(tally.astype('<i8').tobytes()).hexdigest()==w['tally']
        out={m:[measure(z,high) for z,high in zip(v,peaks[m].tolist(),strict=True)] for m,v in cells.items()}
        for m,rows in out.items():
            anchor(rows[0],ref['methods'][CONTROL]['equal_steps'])
            anchor(rows[4],ref['methods'][m]['equal_steps'])
            assert rows[0]==out[METHODS[0]][0]
        records[k]=out
    return dict(source=sha256(raw).hexdigest(),budget=n,fractions=[i/8 for i in LEVELS],
                fields=FIELDS,types=['failure','safety','timeout'],windows=records)


if __name__=='__main__':
    assert len(sys.argv)==3
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))

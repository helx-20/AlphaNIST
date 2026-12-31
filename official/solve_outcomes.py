"""Fresh-process comparison on the same banks. Counts per 102,400, with two repeats per treatment."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from solve_review import pick,engine_checks,sig,digest,BASE,MODES,CAPTURE,MODEL,LANES,scheduled,value,classify
from probe_stats import intervals
from replica_metric import check_slots

LOCK='4b17c65b1c17102a402274a866003bb691440b5f509d1a59644f88e8267fc16a'
FAMILY=('success','safety','timeout','disagree')
PAIRS=('sn','ds','dn')
SEED=120831


def features(y):
    assert y.shape[-1]==2 and y.dtype.kind in 'iu' and y.min()>=0 and y.max()<=4
    win=y==0
    safety=(y>=1)&(y<=3)
    timeout=y==4
    cols=np.stack((win.mean(-1),safety.mean(-1),timeout.mean(-1),win[...,0]!=win[...,1]),-1)
    assert (cols[...,:3].sum(-1)==1).all()
    return cols


def summaries(y):
    x=features(y)
    tables=np.bincount(5*y[...,0].astype(int).ravel()+y[...,1].ravel(),minlength=25).reshape(5,5)
    return dict(n=y.size//2,success=(y==0).reshape(-1,2).sum(0),table=tables,
                counts=x.reshape(-1,4).sum(0),task=x.sum(axis=(0,2)))


def compare(a,b):
    """New a minus reference b. Marginalise over all four replicate pairs."""
    x=features(a)
    y=features(b)
    diff=x-y
    up=x[...,0]*(1-y[...,0])
    lost=(1-x[...,0])*y[...,0]
    assert np.array_equal(up-lost,diff[...,0])
    return diff,dict(net=diff.reshape(-1,4).sum(0),rescued=up.sum(),lost=lost.sum(),
                     by_task=diff.sum(axis=(0,2)),by_bank=diff.sum(axis=(1,2)))


def joint(x,slots,reps=5000):
    assert x.shape==slots.shape+(12,) and slots.ndim==3 and slots.dtype.kind in 'iu'
    assert np.isfinite(x).all() and (np.abs(x)<=1).all() and reps>=100 and reps%100==0
    rng=np.random.default_rng(SEED)
    res=np.zeros((reps,x.shape[-1]))
    total=0
    for u,w in zip(x,slots,strict=True):
        for z,s in zip(u,w,strict=True):
            _,inv=np.unique(s,return_inverse=True)
            n=np.bincount(inv)
            total+=len(n)
            sums=np.stack([np.bincount(inv,weights=v) for v in z.T],1)
            for j in range(0,reps,100):
                which=rng.integers(0,len(n),size=(100,len(n)))
                mult=np.stack([np.bincount(t,minlength=len(n)) for t in which]).astype(float)
                den=mult@n
                assert np.array_equal(den,n[which].sum(1))
                res[j:j+100]+=(mult@sums)/den[:,None]
    res*=100/(slots.shape[0]*slots.shape[1])
    assert np.allclose(res[:,:4]+res[:,4:8],res[:,8:])
    names=[p+'_'+k for p in PAIRS for k in FAMILY]
    est=100*x.mean((0,1,2))
    return dict(slots=total,seed=SEED,reps=reps,**intervals(dict(zip(names,est,strict=True)),
                                                        dict(zip(names,res.T,strict=True)),names))


def analyze(rows,slots,phase):
    assert list(rows)==list('nsd') and all(y.shape==slots.shape+(2,) for y in rows.values())
    stage={k:summaries(v) for k,v in rows.items()}
    diffs=[]
    pairs={}
    for key in PAIRS:
        d,pairs[key]=compare(rows[key[0]],rows[key[1]])
        diffs.append(d)
    assert np.array_equal(diffs[0]+diffs[1],diffs[2])
    stat=None
    if phase=='formal':
        check_slots(slots)
        stat=joint(np.concatenate(diffs,-1),slots)
        assert stat['slots']==37530 and stat['family']==12
    return dict(stages=stage,pairs=pairs,stats=stat)


def run(root,phase):
    assert phase in ('pilot','formal')
    file=BASE/f'solve120{phase}.json'
    ref=json.loads(file.read_bytes())
    assert digest(BASE/'solve_review.py')==LOCK==ref['review']
    assert ref['collector']==CAPTURE and ref['model']==MODEL and ref['phase']==phase
    assert digest(BASE/'solve_probe.py')==CAPTURE
    engine_checks(ref['records'])
    slots=None
    all_rows={}
    nb=5 if phase=='formal' else 1
    def shape(t):
        return np.stack(t).reshape(nb,-1,5,LANES//5).transpose(0,2,1,3).reshape(nb,5,-1)
    for k in MODES:
        parts=[]
        for rep in '12':
            a=k+rep
            rows,meta=pick(root,phase,k,rep,ref['version'],str(ref['gpu']))
            assert value(meta)==ref['records'][a]
            assert len(rows)==len(ref['batches'])==scheduled(phase)
            buf=[]
            for t,p in zip(rows,ref['batches'],strict=True):
                assert sig(t['raw'])==p['first'][a] and t['initial']==p['initial'][a]
                assert t['draw']==p['source']['draw'] and t['noise']==p['source']['noise']
                buf.append(classify(t['y'].numpy()[:,1:],t['length'].numpy()))
            parts.append(shape(buf))
            pos=shape([r['slots'].numpy() for r in rows]).astype(np.int64)
            if slots is None:
                slots=pos
            assert np.array_equal(pos,slots)
            del rows
        all_rows[k]=np.stack(parts,-1)
    out=analyze(all_rows,slots,phase)
    for k,v in out['stages'].items():
        panel=ref['panels'][k]
        assert np.array_equal(v['table'],panel['table']) and v['counts'][-1]==panel['flip']
        for i,q in enumerate(panel['tasks']):
            assert np.array_equal(summaries(all_rows[k][:,i:i+1])['table'],q['table'])
    for k,p in out['pairs'].items():
        assert p['net'][-1]==ref['effect']['_'.join(k)]['flip']['delta']
    return value(dict(phase=phase,source=digest(file),n=slots.size,arms=list(MODES),metrics=list(FAMILY),**out))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),allow_nan=False,indent=2))

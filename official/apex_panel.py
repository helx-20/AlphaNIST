"""Exploratory 92k five-way inference panel. Re-read both existing controls by trial."""
from pathlib import Path
import sys,json
import numpy as np
import torch
import apex_scale as spec
import force_scale as control
from apex_scale import CARDS,SEEDS,BANKS,digest
from force_panel import detail,counts,report
from probe_stats import intervals
from fixed_five import verify,STAMP,TASKS
from five_development import audit,five_log,summary
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from renew_report import pair

SEED=979260
CODES=('MR','CR','DR','F','A')
NAMES=('k105stayback92','k105forcestay92',*spec.CELLS)
PAIRS=tuple((u,v) for i,v in enumerate(CODES) for u in CODES[:i])
assert len(NAMES)==len(CODES)==5 and len(PAIRS)==10
assert tuple(spec.CELLS.values())==('backdeep','holdfour','stepwise')
ENDS=('success','force_1_5','force_6_32','force_33_plus','other_safety','timeout')
NATIVE={'sevenPoint92.json':'77476ef04494f7cbddfe481b083742b43fdef70ab7cd220e4beb2c8824d927bb',
        'forcePoint92.json':'700b1e9b0e9b0728aea9cae4a9daac4d0d7c1e257799fb338adb562d56bf64fb'}


def classify(types,clock):
    assert types.shape==clock.shape and clock.dtype.kind in 'iu'
    assert np.isin(types,range(6)).all() and ((clock>=1)&(clock<=375)).all()
    force=np.isin(types,[1,2,3])
    assert np.array_equal(force&(clock==1),types==1)
    assert np.array_equal(force&(clock<=5),np.isin(types,[1,2]))
    return np.where(force,1+(clock>5).astype(int)+(clock>32),types)


def compare(cells,slots,reps=5000):
    """Each bank x task resamples slots jointly, including repeated uses of a slot."""
    assert tuple(cells)==CODES and slots.shape[:2]==(5,5) and slots.dtype.kind in 'iu'
    assert all(x.shape==slots.shape and np.isin(x,range(6)).all() for x in cells.values())
    assert reps>=100 and reps%100==0
    y=np.stack([x==0 for x in cells.values()],axis=-1)
    rng=np.random.default_rng(SEED)
    draws=np.zeros((reps,len(CODES)))
    for bank,where in zip(y,slots,strict=True):
        for trials,ids in zip(bank,where,strict=True):
            _,inv=np.unique(ids,return_inverse=True)
            n=np.bincount(inv)
            z=np.stack([np.bincount(inv,weights=v) for v in trials.T],axis=1)
            for i in range(0,reps,100):
                idx=rng.integers(len(n),size=(100,len(n)))
                mult=np.stack([np.bincount(row,minlength=len(n)) for row in idx]).astype(float)
                draws[i:i+100]+=(mult@z)/(mult@n)[:,None]*4
    delta,sim={},{}
    for a,b in PAIRS:
        key=b+'_'+a
        delta[key]=((cells[b]==0).sum()-(cells[a]==0).sum())*100./slots.size
        sim[key]=draws[:,CODES.index(b)]-draws[:,CODES.index(a)]
    return dict(draws=reps,seed=SEED,**intervals(delta,sim,tuple(delta)))


def inspect(root):
    files={}
    def table(name):
        files[name]=digest(Path(name))
        d=report(name)
        verify(d)
        return d
    ref=table('forceScaleCheck105.json')
    assert files['forceScaleCheck105.json']==spec.PLANS['forceScaleCheck105.json']
    old=table('forcePoint92.json')
    new=table('sevenPoint92.json')
    assert all(files[k]==h for k,h in NATIVE.items())
    paths={}
    for code,k in zip(CODES,NAMES,strict=True):
        lib,native=(control,old) if k in control.CELLS else (spec,new)
        m=lib.CELLS[k]
        f=lib.metadata(k)
        files[f.name]=digest(f)
        a=json.loads(f.read_bytes())
        assert a==lib.make(root,m,False)
        n=a['models'][k]
        assert n['name']==lib.label(m) and n['source']==native['totals'][n['name']]['sha']
        assert a['train']==native['training'][n['name']]
        assert n['multiplier']==.6 and n['gpu']==[1]*5
        paths[k]=(lib.endpoint(root,k),n['sha'],files[f.name])
        if lib is control:
            assert files[f.name]==ref['files'][f.name] and n['sha']==ref['totals'][k]['sha']
            if m in control.CONTROLS:
                prev=control.prior(k)
                meta=control.old.metadata(prev)
                files[meta.name]=digest(meta)
                assert files[meta.name]==ref['files'][meta.name]
                paths[prev]=(control.old.endpoint(root,prev),n['sha'],files[meta.name])
    records=[]
    slot=[]
    pieces={n:[] for n in NAMES}
    sub={m:[] for m in CODES}
    for i,(s,sha) in enumerate(BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==SEEDS[i] and digest(folder/'bank.pt')==sha
        stems={k:(control.evaluation(k,s) if k in control.CELLS else k) for k in NAMES}
        rec,raw,ix=audit(folder,s,{k:(n,paths[n][0]) for k,n in stems.items()})
        logs={}
        prev=ref['records'][i]
        for m,k in zip(CODES,NAMES,strict=True):
            n=stems[k]
            p,h,t=paths[n]
            row=rec['models'][k]
            assert row['sha']==h
            logs[k]=five_log('original',n,s,row,p,t,folder)
            assert logs[k]['gpu']==1
            if k in control.CELLS:
                assert n==prev['files'][k] and row==prev['models'][k] and logs[k]==prev['logs'][k]
            path=folder/(n+'.json')
            pieces[k].append(lanes(path,row,raw[k]))
            types=detail(path,row,pieces[k][-1])[0]
            sub[m].append(classify(types,pieces[k][-1][1]))
        assert all(rec[k]==prev[k]==old['records'][i][k]==new['records'][i][k]
                   for k in ('seed','bank','initial','slots'))
        records.append(dict(**rec,logs=logs,files=stems))
        slot.append(ix)
    slots=np.stack(slot)
    check_slots(slots)
    d=dict(order=NAMES,codes=CODES,files=files,scale=.6,at=92000,slots=37530,trials=102400,tasks=list(TASKS),
           records=records,manifest=STAMP,totals=summary(records,NAMES))
    verify(d)
    panel={m:indicators(*np.stack(pieces[n],axis=1)) for m,n in zip(CODES,NAMES,strict=True)}
    cells={m:np.stack(v) for m,v in sub.items()}
    reasons={m:counts(x).tolist() for m,x in cells.items()}
    for m,n in zip(CODES,NAMES,strict=True):
        x=cells[m]
        for k,f,y in [('clean','by_task',x==0),('safety','safety',(x>=1)&(x<=4)),('timeout','timeout',x==5)]:
            np.testing.assert_array_equal(panel[m][k],y)
            assert y.sum((0,2)).tolist()==d['totals'][n][f]
        if n in control.CELLS:
            assert d['totals'][n]==ref['totals'][n]
            assert np.array_equal(np.sum(reasons[m][1:4],axis=0),
                                  np.sum(ref['reasons']['counts'][m][1:4],axis=0))
    d['reasons']=dict(order=ENDS,counts=reasons)
    d['comparisons']={v+'_'+u:pair(panel[v],panel[u]) for u,v in PAIRS}
    d['exploratory']=compare(cells,slots)
    return d


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1])),indent=2,allow_nan=False))

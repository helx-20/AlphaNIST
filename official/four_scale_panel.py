"""Registered 88k four-tenths sensitivity. Never use the paired endpoints for training."""
from pathlib import Path
import json
import sys

import numpy as np
import torch
import dense_scale as six
import four_scale as four
import noise_grid as grid
from dense_scale_panel import read,GRID,PREV
from fixed_five import STAMP,TASKS,verify
from five_development import audit,five_log,summary
from four_scale import HERE,SEEDS,CARDS,BANKS,digest,load,validate
from global_suite import lanes
from long_panel import indicators
from probe_stats import intervals
from replica_metric import check_slots

SEED=970488
KEY={'S':'g78r','P':'plain','M':'mildbag','MR':'backmild'}
ORDER=('S','P','M','MR')
PAIRS=(('MR','M'),('MR','P'),('M','P'))
DESIGN='684f2cd3155125dd73afd023ce8e637106eacdd134b6b0f3454b5c9d4491349a'
SIX='a91122c6269a44e2bba7c57556b12e573ac6b4ef969a2a39e0badda5d4aabb9b'
NATIVE='4301dd7e6606170d1ac7ef6482bac2e3cd7d7002bfd5dd557884510d3261b749'


def identity():
    return {m+str(i):'g78r'+str(i//2) if m=='S' else ('q' if i==4 else 'u')+'97'+KEY[m]+'88'
            for i in (4,6) for m in ORDER}


def collect(root):
    assert digest(HERE/'FOUR_SCALE_CN.md')==DESIGN
    native=read(Path('returnPoint88.json'),NATIVE)
    prev=read(Path('noiseGrid78full.json'),PREV)
    higher=read(Path('denseScaleCheck97all.json'),SIX)
    desc=read(grid.FILE,GRID)
    receipts={grid.FILE.name:GRID,'noiseGrid78full.json':PREV,
              'denseScaleCheck97all.json':SIX,'returnPoint88.json':NATIVE}
    for d in (native,prev,higher):
        verify(d)
    path,record=grid.sources(root)['r']
    assert all(record[k]==native['training']['s84plain84'][k] for k in ('sha','log','age'))
    actor=load(path)['actor_state_dict']
    hosts={}
    refs={}
    for label,key in identity().items():
        level=int(label[-1])
        m=label[:-1]
        if m=='S':
            assert grid.CELLS[key]==('r',level//2)
            dest=grid.checkpoint(root,key)
            expect=grid.build(key,actor)
            validate(load(dest),expect)
            assert expect['diagnostic']['multiplier']==level/10
            assert desc['models'][key]==dict(**expect['diagnostic'],sha=digest(dest),gpu=CARDS)
            assert prev['totals'][key]['success']==(101795 if level==4 else 101793)
            hosts[key]=dest,digest(dest),GRID
            refs[key]=prev
            continue
        spec=four if level==4 else six
        stage=KEY[m]
        assert spec.CELLS[key]==stage
        f=spec.metadata(key)
        receipts[f.name]=digest(f)
        checked=read(f,receipts[f.name])
        assert checked==spec.make(root,stage,False)
        v=checked['models'][key]
        assert v['multiplier']==level/10 and v['gpu']==CARDS
        assert checked['train']==native['training'][v['name']]
        assert v['source']==native['totals'][v['name']]['sha']
        hosts[key]=spec.endpoint(root,key),v['sha'],receipts[f.name]
        if level==6:
            refs[key]=higher
    names=list(hosts)
    records=[]
    slots=[]
    pieces={n:[] for n in names}
    for i,seed in enumerate(SEEDS):
        folder=root/'fiveBanks'/str(seed)
        assert digest(folder/'bank.pt')==BANKS[seed]
        rec,raw,ix=audit(folder,seed,{n:(n,v[0]) for n,v in hosts.items()})
        assert all(all(rec[k]==d['records'][i][k] for k in ('seed','bank','initial','slots'))
                   for d in (prev,native,higher))
        logs={}
        for key,(p,h,t) in hosts.items():
            row=rec['models'][key]
            assert row['sha']==h
            logs[key]=five_log('original',key,seed,row,p,t,folder)
            assert logs[key]['gpu']==CARDS[i]
            if key in refs:
                old=refs[key]['records'][i]
                assert row==old['models'][key] and logs[key]==old['logs'][key]
            pieces[key].append(lanes(folder/(key+'.json'),row,raw[key]))
        records.append(dict(**rec,logs=logs))
        slots.append(ix)
    slots=np.stack(slots)
    check_slots(slots)
    report=dict(manifest=STAMP,trials=102400,slots=37530,order=names,tasks=list(TASKS),
                records=records,totals=summary(records,names),receipts=receipts,scheme=DESIGN)
    verify(report)
    outcomes=[]
    for key in names:
        if key in refs:
            assert report['totals'][key]==refs[key]['totals'][key]
        raw=np.stack(pieces[key],axis=1)
        flags=indicators(*raw)
        for k,f in zip(('clean','safety','timeout'),('by_task','safety','timeout'),strict=True):
            assert flags[k].sum((0,2)).tolist()==report['totals'][key][f]
        outcomes.append(raw[0])
    return report,np.stack(outcomes,axis=-1),slots


def draw_by_task(matrix,slots,reps):
    """Stratified slot resampling. Each replicate shares all outcomes, methods and ages."""
    assert matrix.ndim==4 and slots.shape==matrix.shape[:-1]
    assert matrix.shape[:2]==(5,5) and np.isin(matrix,[-1,0,1]).all()
    assert slots.dtype.kind in 'iu' and slots.min()>=0 and reps>=100 and reps%100==0
    rng=np.random.default_rng(SEED)
    x=np.zeros((5,reps,matrix.shape[-1]))
    for bank,where in zip(matrix,slots,strict=True):
        for i,(y,key) in enumerate(zip(bank,where,strict=True)):
            unique,inv=np.unique(key,return_inverse=True)
            n=np.bincount(inv)
            sums=np.stack([np.bincount(inv,weights=a) for a in y.T],axis=1)
            for j in range(0,reps,100):
                pick=rng.integers(0,len(n),size=(100,len(n)))
                # Count multiplicities once per block, including slots that never change outcomes.
                copies=np.stack([np.bincount(v,minlength=len(n)) for v in pick]).astype(float)
                denom=copies@n
                assert np.array_equal(denom,n[pick].sum(1))
                x[i,j:j+100]+=(copies@sums)/denom[:,None]
    return x*20.


def compare(y,slots,reps=5000):
    order=tuple(identity())
    assert y.shape==(*slots.shape,8) and np.isin(y,(0,1,2)).all()
    hits=y==0
    s=hits.sum((0,1,2))
    boot=draw_by_task(hits,slots,reps).mean(0)
    contrasts=[(m+'4',m+'6') for m in ORDER[1:]]
    contrasts+=[(a+'4',b+'4') for a,b in PAIRS]
    contrasts+=[(m+'4','S4') for m in ORDER[1:]]
    point={}
    draws={}
    for l,r in contrasts:
        i,j=order.index(l),order.index(r)
        tag=l+'_'+r
        point[tag]=100.*float(s[i]-s[j])/slots.size
        draws[tag]=boot[:,i]-boot[:,j]
    assert len(point)==9
    changes={}
    for m in ORDER:
        i=order.index(m+'6')
        j=order.index(m+'4')
        combo=3*y[...,i].astype(np.int64)+y[...,j]
        by_task=np.stack([np.bincount(v.ravel(),minlength=9).reshape(3,3)
                          for v in combo.transpose(1,0,2)])
        matrix=by_task.sum(0)
        assert matrix.sum()==slots.size
        assert matrix.sum(0).tolist()==np.bincount(y[...,j].ravel(),minlength=3).tolist()
        assert matrix.sum(1).tolist()==np.bincount(y[...,i].ravel(),minlength=3).tolist()
        assert matrix[1:,0].sum()-matrix[0,1:].sum()==s[j]-s[i]
        changes[m]=dict(total=matrix.tolist(),by_task=by_task.tolist())
    return dict(**intervals(point,draws,tuple(point)),labels=identity(),seed=SEED,draws=reps,
                transitions=changes,successes=dict(zip(order,s.tolist(),strict=True)))


def run(root):
    table,y,slots=collect(root)
    result=compare(y,slots)
    assert result['transitions']['S']['total'][0][0]==101793-411
    for label,key in identity().items():
        assert table['totals'][key]['success']==result['successes'][label]
    return dict(**table,**result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

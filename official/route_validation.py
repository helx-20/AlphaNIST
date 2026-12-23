"""Describe every step threshold. Resample identical physical slots across policies within table and task."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from fixed_five import TASKS
from route_evidence import read
from route_selection import baseline, direct, lock, panel, same
from route_tables import DEV, CONFIRM
from state_risk import digest


def paired(cells,reps=5000):
    """Rows consist of (slot IDs, status per policy). -1 denotes an excluded episode."""
    assert reps>0 and reps%100==0 and cells
    n=cells[0][0][1].shape[1]
    assert n>=2 and all(len(rows)==5 for rows in cells)
    rng=np.random.default_rng(7341)
    boot=np.zeros((reps,n))
    raw=np.zeros(n)
    groups=[]
    for t in range(5):
        total=np.zeros((reps,n,2),dtype=np.int64)
        counts=np.zeros((n,2),dtype=np.int64)
        for rows in cells:
            slot,y=rows[t]
            assert y.shape==(len(slot),n) and slot.dtype.kind in 'iu' and slot.min()>=0
            assert np.isin(y,(-1,0,1,2)).all()
            ids,inv=np.unique(slot,return_inverse=True)
            groups.append(len(ids))
            ok=(y>=0)
            z=np.stack((y==0,ok),axis=-1).astype(np.int64)
            counts+=z.sum(0)
            if ok.all():
                # The usual complete panel: repeated appearances of a physical start are inseparable.
                weights=np.bincount(inv)
                wins=[np.bincount(inv,weights=win).astype(np.int64) for win in z[:,:,0].T]
                for i in range(0,reps,100):
                    pick=rng.integers(0,len(ids),(100,len(ids)))
                    total[i:i+100,:,1]+=weights[pick].sum(1)[:,None]
                    for j,v in enumerate(wins):
                        total[i:i+100,j,0]+=v[pick].sum(1)
            else:
                lump=np.zeros((len(ids),n,2),dtype=np.int64)
                np.add.at(lump,inv,z)
                for i in range(0,reps,100):
                    pick=rng.integers(0,len(ids),(100,len(ids)))
                    total[i:i+100]+=lump[pick].sum(1)
        assert counts[:,1].min()>0 and total[:,:,1].min()>0
        boot+=20*total[:,:,0]/total[:,:,1]
        raw+=20*counts[:,0]/counts[:,1]
    return raw,boot,groups


def differences(scores,draws,ref,screen):
    d=scores-scores[ref]
    z=draws-draws[:,[ref]]
    out=[]
    for i,c in enumerate(d):
        out.append(dict(pp=float(c),interval=np.percentile(z[:,i],[2.5,97.5]).tolist()))
    if screen:
        # A descriptive, centered maximum deviation over the six step choices on these two tables.
        trials=list(range(2,8))
        width=float(np.percentile(np.abs(z[:,trials]-d[trials]).max(1),95))
        for j in trials:
            out[j]['simultaneous']=[float(d[j]-width),float(d[j]+width)]
    return out


def assemble(rows):
    old=rows[0]
    slots=np.full(20480,-1,dtype=np.int64)
    y=np.full((20480,len(rows)),-1,dtype=np.int8)
    for j,item in enumerate(rows):
        same(old,item)
        rec,x=item
        ids=x['lane']
        assert np.array_equal(x['task'],ids%2560//512)
        assert len(ids)==len(np.unique(ids))==rec['valid'] and len(ids)+rec['excluded']==20480
        assert np.all((slots[ids]<0)|(slots[ids]==x['slot']))
        slots[ids]=x['slot']
        y[ids,j]=x['y']
    task=np.arange(len(slots))%2560//512
    good=slots>=0
    return [(slots[good&(task==t)],y[good&(task==t)]) for t in range(5)]


def collect(root,name,selected,seeds,levels):
    screen=seeds==DEV
    if screen:
        assert len(levels)==6
    else:
        assert seeds==CONFIRM and levels==[selected['interior']['step']['level']]
    first=selected['interior']['start']['level']
    cells=[]
    results=[]
    for seed in seeds:
        runs=[baseline(root,seed),direct(root,name,seed)]
        runs.extend(read(root,name,'step',v,seed) for v in levels)
        runs.append(read(root,name,'start',first,seed))
        cells.append(assemble(runs))
        results.append([r for r,_ in runs])
        j=levels.index(selected['interior']['step']['level'])
        for key,i in (('old',0),('new',1),('step',2+j),('start',-1)):
            assert results[-1][i]==selected['reports'][str(seed)][key]
    table=[panel(list(a)) for a in zip(*results,strict=True)]
    scores,draws,groups=paired(cells)
    assert np.max(np.abs(scores-np.array([a['macro'] for a in table])*100))<1.e-10
    for ref,label in [(0,'vs_old'),(1,'vs_new')]:
        for row,info in zip(table,differences(scores,draws,ref,screen),strict=True):
            row[label]=info
    return dict(seeds=list(seeds),slots=sum(groups),trials=20480*len(seeds),rows=table)


def run(root,name):
    path=Path('routeLock64-'+name+'.json')
    proof=digest(path)
    selected=json.loads(path.read_bytes())
    assert selected==lock(root,name)
    screen=Path('routeScreen64-'+name+'.json')
    assert digest(screen)==selected['step']
    full=json.loads(screen.read_bytes())
    levels=[a['level'] for a in full['candidates']]
    early=collect(root,name,selected,DEV,levels)
    for a,b in zip(early['rows'][2:8],full['candidates'],strict=True):
        assert all(a[k]==v for k,v in b.items())
    best=selected['interior']['step']['level']
    later=collect(root,name,selected,CONFIRM,[best])
    assert digest(path)==proof
    return dict(name=name,proof=proof,old=selected['proof']['old'],new=selected['proof']['new'],
                task_order=list(TASKS),reps=5000,level=best,early=early,confirm=later)


if __name__=='__main__':
    assert len(sys.argv)==3
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]),indent=2,allow_nan=False))

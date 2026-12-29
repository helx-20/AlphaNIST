"""Paired clean outcomes and force events on the two pre-specified windows."""
from pathlib import Path
import json,sys
import numpy as np
from force_panel import CODES,types,FLAGS,counts,reasons,ENDS
from search_scoring import batch
from seven_stats import draw_by_task
from probe_stats import intervals
import far_panel as late
import force_panel as early

FIRST=(89,90,91,92)
LAST=(97,98,99,100)
AGES=(*FIRST,96,*LAST)
NAMES=('CR_MR','CR_P','C_M','C_P','CR_C','interaction','MR_CR_force','M_C_force')
SEED=105100


def contrast(y):
    """First axis is checkpoint. Last is ordered P M MR C CR. Values are cause codes."""
    assert y.ndim==5 and y.shape[1:3]==(5,5) and y.shape[-1]==5
    assert np.isin(y,range(6)).all() and tuple(CODES)==('P','M','MR','C','CR')
    p,m,r,c,s=np.moveaxis((y==0).astype(np.int8),-1,0)
    f=((y>=1)&(y<=3)).astype(np.int8)
    return np.stack([s-r,s-p,c-m,c-p,s-c,s-r-c+m,f[...,2]-f[...,4],f[...,1]-f[...,3]],-1)


def analyze(y,slots,scaled=False,reps=5000):
    assert y.shape[0]==(1 if scaled else len(AGES)) and slots.shape==y.shape[1:-1]
    labels=(100,) if scaled else AGES
    d=contrast(y)
    values={a:d[i].sum((0,1,2)).tolist() for i,a in enumerate(labels)}
    # Draw existing -1,0,1 columns first. Interaction is assembled AFTER resampling.
    keep=[i for i in range(8) if i!=5]
    subset=[0] if scaled else [i for i,a in enumerate(AGES) if a!=96]
    x=np.moveaxis(d[subset][...,keep],0,-2).reshape(*slots.shape,-1)
    def summary(v):
        v=v.reshape(*v.shape[:-1],len(subset),7)
        v=np.concatenate([v[...,:5],(v[...,0]-v[...,2])[...,None],v[...,5:]],-1)
        out={}
        for i,k in enumerate(NAMES):
            if scaled:
                out[k]=v[...,0,i]
            else:
                end=v[...,-4:,i].mean(-1)
                out[k+'_late']=end
                out[k+'_change']=end-v[...,:4,i].mean(-1)
        return out
    seed=SEED+int(scaled)
    point=summary(x.mean((0,1,2))*100.)
    draws=summary(draw_by_task(x,slots,reps,seed).mean(0))
    result=intervals(point,draws,tuple(point))
    assert result['family']==(8 if scaled else 16)
    for j,k in enumerate(NAMES):
        if scaled:
            np.testing.assert_allclose(point[k],values[100][j]*100/slots.size,atol=1e-12)
        else:
            a,b=[np.mean([values[t][j] for t in w])*100/slots.size for w in (FIRST,LAST)]
            np.testing.assert_allclose([point[k+'_late'],point[k+'_change']],[b,b-a],atol=1e-12)
    status=None
    if not scaled:
        ok=lambda x:result['items'][x]['joint'][0]>0
        status=dict(both_positive=all(ok(x+'_late') for x in ('CR_MR','MR_CR_force')),
                    success_growth=ok('CR_MR_change'),force_growth=ok('MR_CR_force_change'))
    return dict(**result,seed=seed,draws=reps,scaled=scaled,ages=labels,names=NAMES,
                changes=values,gate=status,trials=slots.size,
                slots=sum(len(np.unique(u)) for bank in slots for u in bank))


def outcomes(root,point,labels,panel):
    """Re-read all terminal flags. Also supports the single-card inference records."""
    cells=[]
    for row in point['records']:
        groups=[]
        for label in labels:
            n=row.get('files',{}).get(label,label)
            f=root/'fiveBanks'/str(row['seed'])/(n+'.json')
            assert late.digest(f)==row['models'][label]['record']
            a=json.loads(f.read_bytes())['trials']
            assert len(a)==8 and all(r['flags']==FLAGS for r in a)
            g=batch(types(np.stack([r['outcome'] for r in a]),np.stack([r['length'] for r in a])))
            groups.append(g)
        cells.append(np.stack(groups,-1))
    value=np.stack(cells)
    assert value.shape==(5,5,4096,5)
    detail={}
    for m,n,v in zip(CODES,labels,np.moveaxis(value,-1,0),strict=True):
        group=panel[m]
        for test,k in ((v==0,'clean'),((v>=1)&(v<=4),'safety'),(v==5,'timeout')):
            np.testing.assert_array_equal(test,group[k])
        assert int((v==0).sum())==point['totals'][n]['success']
        detail[m]=counts(v).tolist()
        if 'reasons' in point:
            assert detail[m]==point['reasons']['counts'][m]
    return value,detail


def run(root):
    slots=None
    files={}
    data=[]
    models=set()
    results={}
    for a in AGES:
        mod=early if a<=92 else late
        f=Path(('force' if a<=92 else 'far')+f'Point{a}.json')
        point,panel,index=mod.collect(root,a)
        assert json.loads(json.dumps(point,allow_nan=False))==mod.report(f.name)
        files[f.name]=late.digest(f)
        if slots is None:
            slots=index
        np.testing.assert_array_equal(index,slots)
        labels=[mod.at(a,m)[0] for m in CODES]
        assert labels==point['order'][1:]
        models.update(point['training'][n]['sha'] for n in labels)
        x,results[a]=outcomes(root,point,labels,panel)
        data.append(x)
    assert len(models)==5*len(AGES)
    result=analyze(np.stack(data),slots)
    assert result['slots']==37530 and result['trials']==102400
    return dict(**result,counts=results,causes=ENDS,inputs=files)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

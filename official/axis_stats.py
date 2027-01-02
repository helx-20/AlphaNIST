"""Cross the mean, fourth scale and other scales. No model or threshold selection."""
import json,sys
from pathlib import Path
import numpy as np
from bridge_rules import TEST,digest
from bridge_stats import groups,draw_by_task,intervals,diff,summary
from bridge_read import load_verified
from swap_stats import verified as paired_scales
from axis_router import CODES,CARDS,align
import axis_read

SEED=144325
CASES=('old','mean','four','mfour','other','mother','scale','new')
PARTS=(('mean',1),('four',2),('other',4))
NAMES=('fnhb114','fnhd114','fnhz114','fnhb120','fnhd120')


def verified(root,folder):
    files,slots,before,y=paired_scales(root,folder,NAMES)
    full=json.loads((folder/'meanScale144all.json').read_bytes())
    for name in NAMES:
        assert files[name]==full['files'][name]
        more={c:[] for c in CODES}
        for c in CODES:
            rec=[]
            for s,g in zip(TEST,CARDS,strict=True):
                orig=load_verified(root,name,'new',s,g)
                new=axis_read.load_verified(root,name,c,s,g)
                align(orig,new,c)
                more[c].append(new[0])
                rec.append(new[1]['y'])
            y[name][c]=groups(np.stack(rec))
        files[name]['axis']=more
    return files,slots,before,y


def expand(values):
    assert len(values)==8
    d={'total':values[7]-values[0]}
    for name,i in PARTS:
        pieces=[]
        for mask in range(8):
            if mask&i:continue
            value=values[mask|i]-values[mask]
            d[name+'_'+str(mask)]=value
            pieces.append(value*(2 if mask in (0,7-i) else 1))
        d[name]=sum(pieces)/6.
    a,b,c,e,f,g,h,j=values
    d['triple']=j-e-g-h+b+c+f-a
    np.testing.assert_allclose(d['mean']+d['four']+d['other'],d['total'],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(d['mean']+d['triple']/6.,(b-a+j-h)*.5,atol=1.e-12,rtol=0.)
    return d


def analyze(slots,before,outcomes,reps=5000):
    assert slots.shape==before.shape==(5,5,4096) and np.isin(before,(0,1,2)).all()
    assert set(outcomes)==set(NAMES)
    vec=[]
    meta={}
    for name in NAMES:
        r=outcomes[name]
        assert set(r)==set(CASES[1:])
        q={}
        for c in CASES[1:]:
            y=r[c]
            assert y.shape==before.shape and np.isin(y,(0,1,2)).all()
            g=(y==0).astype('i1')-(before==0).astype('i1')
            vec.append(g)
            q[c]=dict(summary=summary(y),old=diff(before,y))
            assert q[c]['old']['net']==int(g.sum())
        meta[name]=q
    a=np.stack(vec,-1)
    x=a.sum((0,1,2))/1024.
    y=draw_by_task(a,slots,reps,SEED).mean(0)
    points,draws={},{}
    for i,name in enumerate(NAMES):
        s=slice(7*i,7*(i+1))
        est=expand([0.,*x[s]])
        boot=expand([np.zeros(reps),*y[:,s].T])
        for k,v in est.items():
            points[name+'_'+k]=float(v)
            draws[name+'_'+k]=boot[k]
    assert len(points)==85
    return dict(rows=meta,old=summary(before),stats=intervals(points,draws,tuple(points)),seed=SEED,draws=reps)


if __name__=='__main__':
    root,folder=map(Path,sys.argv[1:])
    fi,slots,b,y=verified(root,folder)
    print(json.dumps(dict(files=fi,ref=digest(folder/'meanScale144all.json'),**analyze(slots,b,y)),
                     sort_keys=True,allow_nan=False))

"""Check slot priors against previous training actions before simulation."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from online_starts import CAP,HALF,SPAN,propose
from proposal_replay import alternatives,project,describe,eligible
from search_trial import Trial
from slot_prior import PRIORS,reference
from state_risk import digest,load


def inspect(cells,summary,ticks):
    p,q,alt,never=alternatives(cells,summary)
    end,_,slot,length,result,bits,_=summary['rows'].numpy().T
    start=end-length
    take=eligible(start,result,ticks)
    cuts=np.array(summary['boundaries'])
    ids=np.searchsorted(cuts,start,side='right')-1
    np.testing.assert_array_equal((p[slot]/q[ids,slot]).astype(np.float32),bits.view(np.float32))
    h=torch.zeros((len(p),3),dtype=torch.float64)
    windows=[]
    modes=('uniform','history',*PRIORS)
    projections=[]
    for j,tick in enumerate(cuts):
        if j:
            earlier=(start>=(j-1)*SPAN)&(start<j*SPAN)
            assert earlier.any() and (end[earlier]<tick).all() and (result[earlier]>0).all()
            h.mul_(2**(-SPAN/HALF))
            h.index_add_(0,torch.from_numpy(slot[earlier].astype(np.int64)),
                         torch.from_numpy(np.stack([length[earlier],result[earlier]>0,
                                                    result[earlier]>=2],1)).double())
        x=propose(cells,h,'history').numpy()
        np.testing.assert_allclose(x,q[j],atol=1.e-15,rtol=1.e-12)
        np.testing.assert_allclose(reference(cells.numpy(),h.numpy(),'history'),q[j],atol=1.e-15,rtol=1.e-12)
        rows=take&(ids==j)
        assert rows.any()
        slotid=slot[rows]
        y=result[rows]
        cost=length[rows]
        hard=never[j,slotid]
        flags=(y>=2,y==3,(y==3)&(cost>5),y==2,(y>=2)&hard)
        data={}
        group=[]
        for name in modes:
            if name=='uniform':
                law=p
            elif name=='history':
                law=q[j]
            else:
                law=propose(cells,h,name).numpy()
                np.testing.assert_allclose(law,reference(cells.numpy(),h.numpy(),name),
                                           atol=1.e-15,rtol=1.e-12)
                if name=='variance':
                    np.testing.assert_allclose(law,alt[j],atol=1.e-15,rtol=1.e-12)
            assert (law>=.5*p).all()
            if j==0:
                np.testing.assert_allclose(law,p,atol=1.e-15,rtol=1.e-12)
            data[name]=dict(tv=.5*float(abs(law-q[j]).sum()),
                            min_weight=float((p/law).min()),max_weight=float((p/law).max()),
                            type_mass=np.bincount(cells.numpy().astype(int)//5,law,minlength=7).tolist())
            ratio=law[slotid]/q[j,slotid]
            group.append(project(cost,flags,hard,ratio,p[slotid]/law[slotid]))
        windows.append(dict(first=int(tick),observed=int(rows.sum()),laws=data))
        projections.append(group)
    total=np.sum(projections,0)
    np.testing.assert_array_equal(total[:,0],length[take].sum())
    assert total[1,1]==int(take.sum()) and total[1,4]==int((take&(result>=2)).sum())
    return modes,total,windows


def run(target):
    t=Trial('history',66,1000)
    folder=t.folder(target)
    src=Path(t.stem+'.json')
    assert digest(src)=='dbe502e014e7e3666d2d6ce4b161f59f0c372a3c64df865c8906c706e3038dcd'
    report=json.loads(src.read_text())
    workers=[]
    rows=[]
    for s,r in zip(t.seeds,report['ranks'],strict=True):
        main=folder/f'control-{s}.pt'
        assert digest(main)==r['record']
        a=load(main)
        assert a['seed']==s and a['bank']==r['bank'] and a['ticks']==32000
        names,v,w=inspect(a['slots']['cells'],a['draw_summary'],a['ticks'])
        workers.append(dict(seed=s,source=r['record'],windows=w))
        rows.append(v)
    out={m:describe(row) for m,row in zip(names,np.sum(rows,0),strict=True)}
    return dict(source=digest(src),input_trial=t.stem,workers=workers,summary=out)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

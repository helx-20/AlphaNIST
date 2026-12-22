"""Measure changes to q on the same completed cohorts of the original history run."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

from cause_tilt import TILTS,mass,reference
from five import TASKS
from online_starts import HALF,SPAN,propose
from proposal_replay import alternatives,project,describe,eligible
from state_risk import digest,load


def inspect(cells,summary,ticks):
    p,q,_,never=alternatives(cells,summary)
    end,_,slot,length,result,bits,_=summary['rows'].numpy().T
    start=end-length
    take=eligible(start,result,ticks)
    cuts=np.array(summary['boundaries'])
    ids=np.searchsorted(cuts,start,side='right')-1
    np.testing.assert_array_equal((p[slot]/q[ids,slot]).astype(np.float32),bits.view(np.float32))
    h=torch.zeros((len(cells),4),dtype=torch.float64)
    early=np.zeros(len(cells))
    rates={k:torch.zeros(len(cells),dtype=torch.float64) for k in TILTS}
    tables=[]
    windows=[]
    names=('uniform','history',*TILTS)
    for j,tick in enumerate(cuts):
        if j:
            past=(start>=(j-1)*SPAN)&(start<j*SPAN)
            assert past.any() and (end[past]<tick).all() and (result[past]>0).all()
            s=torch.from_numpy(slot[past].astype(np.int64))
            L=torch.from_numpy(length[past])
            y=torch.from_numpy(result[past])
            decay=2**(-SPAN/HALF)
            h.mul_(decay)
            h.index_add_(0,s,torch.stack((L,y>0,y>1,y==3),1).double())
            early*=decay
            early+=np.bincount(slot[past&(result==3)&(length<=5)],minlength=len(cells))
            for k,v in rates.items():
                v.mul_(decay).index_add_(0,s,mass(L,y,k))
        x=propose(cells,h[:,:3]).numpy()
        np.testing.assert_allclose(x,q[j],atol=1.e-15,rtol=1.e-12)
        rows=take&(ids==j)
        assert rows.any()
        si=slot[rows]
        result_j=result[rows]
        cost=length[rows]
        hard=never[j,si]
        flags=(result_j>=2,result_j==3,(result_j==3)&(cost>5),result_j==2,(result_j>=2)&hard)
        compare={}
        by_law={}
        laws={'uniform':p,'history':q[j]}
        for floor in (.25,0.):
            proposals={}
            for k in TILTS:
                data=h[:,:3].clone()
                data[:,2]=(1-floor)*rates[k]+floor*h[:,2]
                law=propose(cells,data,k).numpy()
                if not floor:
                    np.testing.assert_allclose(law,reference(cells.numpy(),h.numpy(),early,k),
                                               atol=1.e-15,rtol=1.e-12)
                assert (law>=.5*p).all()
                proposals[k]=law
            compare[str(floor)]={a+'/'+b:.5*abs(proposals[a]-proposals[b]).sum()
                                 for a,b in combinations(TILTS,2)}
        laws.update(proposals)
        totals=[]
        for k,law in laws.items():
            if j==0:
                np.testing.assert_allclose(law,p,rtol=1.e-12,atol=1.e-15)
            stats=project(cost,flags,hard,law[si]/q[j,si],p[si]/law[si])
            totals.append(stats)
            by_law[k]=dict(tv=.5*abs(law-q[j]).sum(),max_weight=max(p/law),
                           mass_with_history=[float(law[a>0].sum()) for a in
                                              (early,h[:,3].numpy()-early,(h[:,2]-h[:,3]).numpy())])
        windows.append(dict(first=int(tick),starts=int(rows.sum()),tv=compare,laws=by_law))
        tables.append(totals)
    total=np.sum(tables,0)
    np.testing.assert_array_equal(total[:,0],length[take].sum())
    assert total[1,1]==int(take.sum()) and total[1,4]==int((take&(result>=2)).sum())
    return names,total,windows


def run(target):
    stem='SearchHistoryS66U1000'
    src=Path(stem+'.json')
    assert digest(src)=='dbe502e014e7e3666d2d6ce4b161f59f0c372a3c64df865c8906c706e3038dcd'
    report=json.loads(src.read_text())
    workers=[]
    rows=[]
    refresh=[]
    for s,r in zip((66,67),report['ranks'],strict=True):
        main=target/'search'/stem/f'control-{s}.pt'
        assert digest(main)==r['record']
        a=load(main)
        assert a['seed']==s and a['bank']==r['bank'] and a['ticks']==32000
        names,v,w=inspect(a['slots']['cells'],a['draw_summary'],a['ticks'])
        workers.append(dict(seed=s,source=r['record'],windows=w))
        rows.append(v)
        refresh.extend(w[1:])
    assert len(refresh)==38
    out={m:describe(row) for m,row in zip(names,np.sum(rows,0),strict=True)}
    mean={f:{pair:np.mean([r['tv'][f][pair] for r in refresh]) for pair in idx}
          for f,idx in refresh[0]['tv'].items()}
    return dict(source=digest(src),input_trial=stem,tasks=list(TASKS),config=TILTS,
                workers=workers,mean_tv=mean,summary=out)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))

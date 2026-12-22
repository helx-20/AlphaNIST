"""Second moments of resampling coefficients on the history arm's fixed trace."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from advantage_check import sha_file
from advantage_trace import FIELDS
from five import TASKS
from online_starts import CAP
from search_trial import Trial
from slot_advantage import episode_sums,replay,compare
from state_risk import load,digest


def overlap(cells,rows,cut,rms,rates,limit):
    """Observed held-forward outcomes at the top tenth of each worker/task ranking."""
    end,_,slot,length,result,bits,_=rows.T
    start=end-length
    versions=np.searchsorted(cut,start,side='right')-1
    assert (versions>=0).all()
    out={}
    for j,name in enumerate(TASKS):
        ids=np.flatnonzero(cells.numpy()%5==j)
        selected=np.zeros_like(rms,dtype=bool)
        corr=[]
        for k in range(1,len(cut)):
            if cut[k]>limit:
                continue
            x,y=rms[k,ids],rates[k,ids]
            if np.ptp(x)==0:
                continue
            if np.ptp(y)>0:
                corr.append(float(np.corrcoef(x,y)[0,1]))
            ordered=ids[(-x).argsort(kind='stable')]
            selected[k,ordered[:max(1,len(ids)//10)]]=True
        mask=(start<=limit)&selected[versions,slot]
        ok,bad=mask&(result==1),mask&(result>=2)
        assert mask.sum()==ok.sum()+bad.sum()
        out[name]=dict(corr=corr,success=int(ok.sum()),failed=int(bad.sum()),
                       weight=float(bits[mask].view(np.float32).sum(dtype=np.float64)),
                       failed_weight=float(bits[bad].view(np.float32).sum(dtype=np.float64)))
    return out


def pooled(inputs):
    ss=np.sum([v[0] for v in inputs],axis=0)
    realized=np.sum([v[1] for v in inputs],axis=0)
    actions=sum(z['actions'] for v in inputs for z in v[2])
    assert (ss>0).all() and np.isfinite(ss).all() and actions>0
    fields=('raw','standardized','scaled_raw','scaled_standardized')
    result=dict(actions=actions)
    for label,row in zip(('uniform','history','rms'),ss,strict=True):
        result[label]={k:dict(value=float(x/actions),relative=float(x/y))
                       for k,x,y in zip(fields,row,ss[0],strict=True)}
    result['recorded_loss']={k:float(x/actions) for k,x in zip(fields[:2],realized,strict=True)}
    by_task={}
    for name in TASKS:
        a=[v[3][name] for v in inputs]
        correlations=[x for r in a for x in r['corr']]
        w=sum(r['weight'] for r in a)
        by_task[name]=dict(versions=len(correlations),
                           median_r=float(np.median(correlations)) if correlations else None,
                           high_success=sum(r['success'] for r in a),
                           high_failed=sum(r['failed'] for r in a),
                           high_weighted_failure_rate=sum(r['failed_weight'] for r in a)/w if w else None)
    result['association']=by_task
    return result


def run(root,trial,advantage,reference):
    proof=Path(trial.stem+'.json')
    record=json.loads(proof.read_text())
    v=json.loads(advantage.read_text())
    p=json.loads(reference.read_text())
    assert record['name']==trial.name=='history' and record['solver_faults']==0
    assert record['stem']==trial.stem==v['name']==p['stem']
    assert digest(proof)==v['proof']==p['source']
    assert v['model']==record['model']['sha']
    pieces=[]
    sources=[]
    for seed,r,s in zip(trial.seeds,record['ranks'],v['sources'],strict=True):
        folder=trial.folder(root)
        hist=folder/f'control-{seed}.pt'
        trace=folder/f'advantages-{seed}.pt'
        assert digest(hist)==r['record'] and sha_file(trace)==s['trace']
        a=load(hist)
        z=load(trace)
        assert z['name']==trial.stem and z['fields']==list(FIELDS)
        assert a['seed']==r['seed']==s['seed']==z['seed']==seed
        assert z['data'].shape==(trial.updates,3,32,4096)
        ticks=trial.updates*32
        x=a['draw_summary']
        assert a['ticks']==ticks
        rows=x['rows'].numpy()
        cells=a['slots']['cells']
        energy=episode_sums(z['data'],rows)
        del z
        cut,q,rms,f=replay(cells,rows,energy[:,0],ticks)
        actual=(np.asarray(x['boundaries']),x['laws'].numpy())
        m,w,layers=compare(rows,energy,actual,(cut,q),ticks)
        high=overlap(cells,rows,cut,rms,f,ticks-CAP)
        pieces.append((m,w,layers,high))
        sources.append(dict(seed=seed,trace=s['trace'],history=r['record'],
                            refresh=cut.tolist(),strata=layers,association=high))
    summary=pooled(pieces)
    assert summary['actions']==p['summary']['actual']['actions']
    return dict(stem=trial.stem,model=v['model'],training=v['proof'],advantage=digest(advantage),
                replay=digest(reference),sources=sources,summary=summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('first',type=int)
    parser.add_argument('updates',type=int)
    parser.add_argument('advantage',type=Path)
    parser.add_argument('reference',type=Path)
    args=parser.parse_args()
    t=Trial('history',args.first,args.updates)
    torch.set_num_threads(2)
    print(json.dumps(run(args.root,t,args.advantage,args.reference),indent=2,allow_nan=False))

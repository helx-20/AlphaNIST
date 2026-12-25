"""Evaluate the prespecified three networks on the complete eligible pool with random-only labels."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

from depth_data import held, restore, sha
from depth_stats import FRACTIONS, report, totals
from refit_head import fields, PRICE
from refit_fit import deliver
from fork_head import predict_xy


@torch.no_grad()
def evaluate(jobs, root, cache, fit=None):
    net,_,_,_,_,params,meta=restore(cache)
    models=[]
    if fit is not None:
        from depth_fit import reload_models
        models=reload_models(fit,net,params,meta)
    rows={}
    stats=[]
    for v,i,rank,age,p,pool,label in held(jobs,root):
        x=p['x']
        u=fields(net,x,p['v'],torch.full((len(x),),age))
        w=p['origin'][pool].double()
        g=label[:,6].numpy()
        d=label[:,4:6].mean(1).numpy()
        pred=[predict_xy(params,u)]
        if models:
            from depth_data import first
            f=first(net,x)
            pred += [m.predict(u,f) for m in models]
        part=[]
        for y in pred:
            y=y[pool]
            score=(y[:,0]*w.square()-PRICE*y[:,1]).numpy()
            part.append([totals(score,g,d,q) for q in FRACTIONS])
        t=np.array(part)
        stats.append(t)
        if rank==0:
            start=(v,i,age)
            pending=t
        else:
            assert start==(v,i,age)
            rows.setdefault((v,age),[]).append(t+pending)
    data=report(rows,not models)
    return dict(training=meta, cache=sha(cache), model_file=sha(fit) if models else None,
                cards=len(stats), blocks=len(stats)//2, pairs=24*len(stats),
                **data)


if __name__=='__main__':
    torch.set_num_threads(2)
    jobs, cache, dest=map(Path,sys.argv[1:4])
    out=evaluate(jobs,Path.cwd(),cache,Path(sys.argv[4]) if len(sys.argv)==5 else None)
    print(json.dumps(out['intervals']),flush=True)
    deliver(out,dest)

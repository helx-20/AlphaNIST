"""Paired AUC differences. Stratify by reset cell, cluster by episode.
Intervals condition on fitted models, not training randomness.
"""
import json
import numpy as np
from frozen_rollout import ROOT,TASKS
from pathlib import Path
from step_model import auc


def influence(y,p,e,n):
    # Derivative of the empirical positive-negative pair win fraction
    # when every step of one episode receives the same multiplicative weight.
    a,b=np.sort(p[y==1]),np.sort(p[y==0])
    def mid(x):
        return (np.searchsorted(x,p,"left")+np.searchsorted(x,p,"right"))*.5/len(x)
    val=auc(y,p)
    w=np.where(y==1,(mid(b)-val)/len(a),(1-mid(a)-val)/len(b))
    return val,np.bincount(e,weights=w,minlength=n)


def main():
    groups=np.concatenate([np.load(Path("shards/data")/str(640+j)/(task+"_diag.npz"))["family"]+5*j
                           for j,task in enumerate(TASKS)])
    assert np.array_equal(np.bincount(groups),np.full(100,200))
    n=len(groups)
    scores={}
    ref=None
    for count in (12800,400000):
        for seed in (731,732,733):
            with np.load(ROOT/f"scale_{count}_{seed}.npz") as z:
                fields=[z[k] for k in ("episode","tick","left","label")]
                if ref is None:
                    ref=fields
                else:
                    assert all(np.array_equal(a,b) for a,b in zip(fields,ref))
                scores[count,seed]=z["score"]
    e,t,left,y=ref
    assert np.array_equal(e[t==0],np.arange(n))
    result={}
    for name,m in dict(all=t>=0,first=t==0,early=(t>0)&(left>10),last10=left<=10).items():
        table={}
        for key,p in scores.items():
            val,w=influence(y[m],p[m],e[m],n)
            assert abs(w.sum())<1e-7
            table[key]=(val,w)
        def diff(seed,i):
            return table[400000,seed][i]-table[12800,seed][i]
        delta=[diff(s,0) for s in (731,732,733)]
        mu=float(np.mean(delta))
        w=np.mean([diff(s,1) for s in (731,732,733)],axis=0)
        se=float(np.sqrt(sum(200*np.var(w[groups==g],ddof=1) for g in range(100))))
        result[name]=dict(seed_differences=delta,mean=mu,conditional_normal95=[mu-1.96*se,mu+1.96*se])
    print(result)
    Path("scale_interval.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

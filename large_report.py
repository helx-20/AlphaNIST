"""Matched group bootstrap for raw proportions and equal-cost counts."""
import json
from pathlib import Path
import numpy as np
from split_report import read,describe,paired,WIDTH
from large_split import REPEATS,config


def summarize(x):
    a=describe(x)
    assert a["safety"]+a["timeout"]==a["failed"]
    a.update(raw_proportion=a["failed"]/a["completed"],
             split_per_group_tick=a["splits"]*WIDTH/a["steps"],
             split_per_slot_step=a["splits"]/a["steps"])
    return a


def contrast(a,b):
    rng=np.random.default_rng(71711)
    m,n=a["failed"].shape
    assert m==20 and n==REPEATS*8
    # Same stratified draws for both arms and numerator/denominator.
    ix=rng.integers(n,size=(5000,m,n),dtype=np.int32)
    def rate(x,num,den):
        top=x[num][np.arange(m)[None,:,None],ix].sum((1,2))
        bottom=x[den][np.arange(m)[None,:,None],ix].sum((1,2)) if den else 375*WIDTH*m*n/1e4
        return top/bottom
    res=paired(a,b)
    for k,num,den in [("raw_proportion","failed","completed"),("safety_per10k","safety",None),
                      ("timeout_per10k","timeout",None)]:
        delta=rate(b,num,den)-rate(a,num,den)
        res[k]=dict(paired_bootstrap95=np.quantile(delta,[.025,.975]).tolist())
    return res


def main():
    arms=[[read(arm,*config(i),large=True) for i in range(REPEATS)] for arm in ("plain","we")]
    a,b=[{k:np.concatenate([r[k] for r in v],axis=1) for k in v[0]} for v in arms]
    result=dict(plain=summarize(a),split=summarize(b),paired=contrast(a,b),
                repeats=[[summarize(r) for r in pair] for pair in zip(*arms)])
    Path("large_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["plain"],result["split"],result["paired"])


if __name__=="__main__":
    main()

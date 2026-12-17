"""Independent replay, A/A diagnostic and sensitivity to interval choice."""
import json
import numpy as np
from pathlib import Path
from scipy.stats import t
from split_report import read, describe, paired, WIDTH


def check(a,b):
    result=paired(a,b)
    for key,scale in (("first_weighted",1/WIDTH),("weighted_fail",1e4/(375*WIDTH))):
        d=(b[key]-a[key])*scale
        m,n=d.shape
        v=d.var(axis=1,ddof=1)/(m*m*n)
        df=(n-1)*v.sum()**2/(v@v)
        ci=d.mean()+np.array([-1,1])*t.ppf(.975,df)*np.sqrt(v.sum())
        result[key].update(nonzero_pairs=int(np.count_nonzero(d)),pairs=d.size,
                           approximate_t95=ci.tolist(),approximate_df=float(df))
    return result


def combined(a,b):
    return {k:np.concatenate([a[k],b[k]],axis=1) for k in a}


if __name__=="__main__":
    a,b=read("plain"),read("we")
    c,d=[read(arm,"ensemble_repeat",811930) for arm in ("plain","we")]
    p,q=combined(a,c),combined(b,d)
    result=dict(first=check(a,b),repeat=dict(plain=describe(c),split=describe(d),paired=check(c,d)),
                plain_vs_plain=check(a,c),pooled=dict(plain=describe(p),split=describe(q),paired=check(p,q)))
    print(result["pooled"],flush=True)
    Path("split_check.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

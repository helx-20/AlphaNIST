"""Post hoc. Split-table effects referenced to observed full costs, without adding percentages."""
import json,sys
from pathlib import Path
import numpy as np
from proposal_interaction import AXES,SEED,contrast,costs,resample
from proposal_note import inspect
from proposal_uniform_note import inspect as uniform_check
from stream_note import digest

LABELS=('direct_base','mixed_base','direct_32','mixed_32','uniform_32','uniform_0','ten_32')
PINS={'proposal76formal.json':'7adf04e648c22dd8c959a89acd4a1d61f2ab8fabcc239f0eb7be3562095da5fe','uniform76formal.json':'e064d12285e59621616b7c59576b8e465174813a210d2288f235a4848e3c2ea0'}


def extra(a,b):
    """b has 22 proposal and 3 uniformly transported columns. Shares are recomputed per draw."""
    assert a.ndim==b.ndim==2 and a.shape==(len(b),17) and b.shape[1]==25
    old,left,g,ok=costs(a)
    new,right,h,ok2=costs(b[:,:17])
    assert ok.all() and ok2.all() and (b[:,17:20]>0).all() and (b[:,22:]>0).all()
    orig,slot=left[:,3],right[:,3]
    reverse=b[:,17:18]*b[:,18:20]/b[:,:1]**2
    uniform=b[:,22:23]*b[:,23:25]/b[:,:1]**2
    direct=slot-orig
    mixed=(new-reverse)+(h[:,3]-g[:,3])
    rows,v=contrast(a,b[:,:22])
    assert v.all()
    out=np.stack([direct/old,mixed/old,direct/orig,mixed/orig,
                  slot/uniform-1,new/uniform-1,slot/new-1],axis=1)
    np.testing.assert_allclose(out[:,0],rows[:,0]+rows[:,9],rtol=1.e-10,atol=2.e-12)
    np.testing.assert_allclose(out[:,1],rows[:,10]+rows[:,9],rtol=1.e-10,atol=2.e-12)
    np.testing.assert_allclose(1+out[:,4],(1+out[:,5])*(1+out[:,6]),rtol=1.e-12)
    assert np.isfinite(out).all()
    return np.concatenate([rows,out],axis=1)


def analyze(a,b,n=10000):
    assert a.shape==(288,17) and b.shape==(288,25)
    est=extra(a.sum(0,keepdims=True),b.sum(0,keepdims=True))[0]
    rng=np.random.default_rng(SEED)
    draws=extra(resample(a,rng,n),resample(b,rng,n))
    sd=draws.std(0,ddof=1)
    assert np.isfinite(sd).all() and sd.min()>1.e-12
    peak=np.abs((draws-est)/sd)
    def crit(k):
        return float(np.quantile(peak[:,:k].max((1,2)),.95))
    q0,q1,q=map(crit,(12,14,19))
    assert 0<q0<=q1<=q
    result={}
    for i,k in enumerate(LABELS,12):
        result[k]={}
        for j,axis in enumerate(AXES):
            v,s=map(float,(est[i,j],sd[i,j]))
            result[k][axis]=dict(value=v,sd=s,joint=[v-s*q,v+s*q],
                                 check28=[v-s*q1,v+s*q1] if i<14 else None)
    return dict(seed=SEED,draws=n,family=38,original=q0,check28=q1,critical=q,rows=result)


def run(folder):
    assert all(digest(folder/f)==h for f,h in PINS.items())
    old,fresh=inspect(folder)
    u=uniform_check(folder)
    assert u['source']==PINS['proposal76formal.json']
    a=np.asarray(old['measure'])
    x=np.asarray(fresh['measure'])
    t=np.asarray(u['totals'])
    np.testing.assert_allclose(x[:,:4],t[:,:4],rtol=1.e-11,atol=1.e-10)
    b=np.column_stack([x,fresh['reverse'],t[:,4:]])
    result=analyze(a,b)
    np.testing.assert_allclose(result['original'],fresh['stats']['critical'],rtol=1.e-10)
    return dict(files=PINS,old=fresh['old_report'],evidence=result)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))

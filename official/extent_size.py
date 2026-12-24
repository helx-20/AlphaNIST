"""Design-time scale calculation. Treat repetitions of ranks 13–24 as hypothetical blocks only."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from fork_quota import read_groups
from freeze_report import sha


def assess(x,rep,independent):
    assert x.shape==(4,16,74)
    # Layout c,v followed by [method,cut,number/duration/gain] per candidate start.
    head=x[...,2:].reshape(4,16,4,6,3)[:,:,1,:,1:]
    slab=head[:,:,5]-head[:,:,2]
    known=np.concatenate((x[:,:,:2],head[:,:,5]),-1)
    assert (slab[:,:,0]>0).all()
    def calc(r,s):
        c,v,d,g=r.T
        assert (c>0).all() and (v>0).all()
        out=[]
        for z in (s[:,:2].sum(1),s[:,2:].sum(1)):
            h,f=z.T
            out.append((h*(v-g)-(c+d+h)*f)/(c*v))
            d=d+h
            g=g+f
        return np.stack(out,1)
    base=calc(known.mean((0,1))[None],np.tile(slab.mean((0,1)),(1,6,1)))[0]
    rng=np.random.default_rng(768331)
    vals=[]
    for _ in range(100):
        def draw():
            return np.arange(4)[None,:,None],rng.integers(0,16,size=(100,4,rep//4))
        key=draw()
        rr=known[key].mean((1,2))
        ss=np.stack([slab[draw() if independent else key].mean((1,2)) for i in range(6)],axis=1)
        vals.append(calc(rr,ss))
    arr=np.vstack(vals)
    sd=arr.std(0,ddof=1)
    k=np.quantile((np.abs(arr-base)/sd).max(1),.95)
    return dict(batches=rep,independent=independent,k=float(k),se=sd.tolist(),half=(k*sd).tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    jobs,centers,source=map(Path,sys.argv[1:])
    assert sha(source)=='92106e930595e37be272a44ba4641b034da984e1934691cb51c0a77019846d45'
    x,stats=read_groups(jobs,centers,source)
    print(json.dumps(dict(sha=sha(source),sizes=[assess(x,n,f) for n in (64,128,192,256)
                                              for f in (True,False)]),indent=2,allow_nan=False))

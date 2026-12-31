"""Link a completed success to different attempts from its own initial state, never to itself."""
from pathlib import Path
import sys,json
import torch
import numpy as np
from critical_coverage import restore,network,predict,groupmean,value,digest,BASE


def compare(unit,c,signal,block):
    n=np.bincount(unit)[unit]
    # This formula also excludes the index attempt for non-successful rows.
    m=np.stack([c==1,c!=0],1).astype(float)
    j=np.stack([np.bincount(unit,v)[unit]-v for v in m.T],1)
    assert (j>=0).all() and (j<=n[:,None]-1).all() and (j[:,0]<=j[:,1]).all()
    partner=j/np.maximum(n-1,1)[:,None]
    valid=(n>1)&(c==0)
    signal=signal&valid
    clear=(~signal)&valid
    def table(b):
        return dict(count=b.sum(),units=np.unique(unit[b]).size,partners=int((n[b]-1).sum()),
                    contact_or_any=partner[b].sum(0),has_other=(j[b]>0).sum(0))
    n0=np.bincount(block,clear)[block]
    n1=np.bincount(block,signal)[block]
    good=signal&(n0>0)
    w=clear*n1/np.maximum(n0,1)
    assert np.isclose(w.sum(),good.sum())
    return dict(peak=table(signal),control=table(clear),matched=table(good),
                reference=w@partner,blocks=np.unique(block[good]).size)


def bands(score,g):
    # Grouped ties share the same midrank. No use of recorded failures.
    out=np.full(len(g),-1,dtype=int)
    for k in np.unique(g):
        w=(g==k)
        x=score[w]
        r=np.sort(x)
        mid=(np.searchsorted(r,x,'right')+np.searchsorted(r,x,'left'))/(2*len(x))
        out[w]=k*10+np.floor(mid*10).astype(int)
    assert ((out//10)==g).all()
    return out


def run(root):
    p,x,proof=restore(root)
    net,h=network(root,98)
    v=predict(net,x).softmax(1)[:,1:].double().sum(1).numpy()
    s=groupmean(v,p['unit'])
    b=bands(s,p['bank']*5+p['task'])
    results={}
    for r in (1,2,4,8):
        for task in range(-1,5):
            a=np.ones(len(s),bool) if task<0 else (p['task']==task)
            results.setdefault(r,{})[task]=compare(p['unit'][a],p['code'][a],p['run'][a]>=r,b[a])
    return value(dict(proof=proof,risk=h,algorithm=digest(Path(__file__)),results=results))


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))

"""Within-pool versus total spread for one stochastic PPO update. Uses per-pool Gram records."""
import json
from pathlib import Path
import sys
import numpy as np

METHODS=('same','fresh','four','mix','phase','minimum')
PAIRS=tuple((k,0) for k in range(1,6))+((5,4),)
ARMS=('base','both')
MEASURES=('grad_order','grad_total','delta_order','delta_total','delta_mse')
SEED=1302065
N=24


def parts(g,w):
    # g[x,i,a,j,b] = <mean_i,a, mean_j,b>, w[x,i,a] = ||draw1-draw2||^2/2
    _,n,m=w.shape
    assert g.shape==(2,n,m,n,m) and n>2 and m==len(METHODS)
    assert np.isfinite(g).all() and np.isfinite(w).all() and (w>=0).all()
    assert np.allclose(g,g.transpose(0,3,4,1,2),rtol=1.e-12,atol=1.e-14)
    total=g.sum((1,3))
    trace=np.trace(g,axis1=1,axis2=3)
    corr=(total-trace)/(n*(n-1))
    full=(trace-total/n)/(n-1)
    between=np.diagonal(full,axis1=1,axis2=2)
    noise=w.mean(1)
    unconditional=between+noise*.5
    assert (noise>0).all() and (unconditional>0).all()
    return noise,unconditional,corr


def compute(g,w):
    noise,v,b=parts(g,w)
    ans=[]
    for new,ref in PAIRS:
        bias=b[1,new,new]+b[1,ref,ref]-2*b[1,new,ref]
        ans.append([noise[0,new]/noise[0,ref],v[0,new]/v[0,ref],
                    noise[1,new]/noise[1,ref],v[1,new]/v[1,ref],
                    (v[1,new]+bias)/v[1,ref]])
    return np.asarray(ans)


def jack(g,w):
    n=w.shape[1]
    values=compute(g,w)
    loo=[]
    for j in range(n):
        ix=np.arange(n)!=j
        loo.append(compute(g[:,ix][:,:,:,ix,:],w[:,ix]))
    x=np.stack(loo)
    return values,(x.mean(0)-x)*np.sqrt((n-1)/n)


def joint(tables,reps=10000):
    assert len(tables)==2
    a,z=map(np.stack,zip(*(jack(g,w) for g,w in tables)))
    assert z.shape[0]==2 and z.shape[2:]==(6,5) and a.size==60
    se=np.sqrt((z*z).sum(1))
    varying=se>5.e-13
    assert (np.abs(a[~varying]-1)<1.e-10).all()
    se[~varying]=0
    rng=np.random.default_rng(SEED)
    signed=rng.integers(0,2,(reps,2,z.shape[1]),dtype=np.int8)*2-1
    draw=np.einsum('ran,anpm->rapm',signed,z)
    maxima=np.abs(draw[:,varying]/se[varying]).max(axis=1)
    t=float(np.quantile(maxima,.95,method='higher'))
    result={}
    for l,arm in enumerate(ARMS):
        for j,(q,p) in enumerate(PAIRS):
            info={}
            for k,label in enumerate(MEASURES):
                u=a[l,j,k]
                h=se[l,j,k]
                info[label]=dict(ratio=u,se=h,interval=[u-t*h,u+t*h])
            info['passed']=all(info[key]['interval'][1]<1 for key in ('delta_total','delta_mse'))
            result[f'{arm}_{METHODS[q]}_vs_{METHODS[p]}']=info
    return dict(seed=SEED,reps=reps,critical=t,varying=int(varying.sum()),results=result)


def summarize(a):
    assert len(a)==2
    tables=[]
    extra={}
    for doc,arm in zip(a,ARMS,strict=True):
        assert doc['method']==arm and doc['mode']=='formal' and doc['count']==N
        assert doc['methods']==list(METHODS)
        for start in (0,64):
            block=doc['windows'][str(start)]
            g,w=map(lambda k:np.asarray(block[k],dtype=np.float64),('gram','within'))
            assert w.shape==(2,N,6)
            noisy,v,c=parts(g,w)
            extra[f'{arm}_{start}']=dict(order=noisy.tolist(),total=v.tolist(),signal=c.tolist(),
                 ratios=compute(g,w).tolist())
            if start==64:
                tables.append((g,w))
    return dict(main=joint(tables),descriptive=extra,arms=ARMS,methods=METHODS,pairs=PAIRS,
                measures=MEASURES,units=N)


if __name__=='__main__':
    assert len(sys.argv)==3
    docs=[json.loads(Path(x).read_text()) for x in sys.argv[1:]]
    print(json.dumps(summarize(docs),sort_keys=True,allow_nan=False))

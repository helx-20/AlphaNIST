"""Keep the original 60-comparison family intact; separate simultaneous limits for 20 extra contrasts."""
from pathlib import Path
import sys
import json
import numpy as np
import clean_shadow_stats as prior
from clean_shadow_stats import MEASURES,ARMS,N
METHODS=prior.METHODS+('global',)
SEED=1302077
assert prior.METHODS==('same','fresh','four','mix','phase','minimum')
assert prior.PAIRS[-2:]==((5,0),(5,4))


def arrays(doc,start):
    block=doc['windows'][str(start)]
    g,w=map(lambda k:np.asarray(block[k],dtype=np.float64),('gram','within'))
    assert g.shape==(2,N,7,N,7) and w.shape==(2,N,7)
    assert np.allclose(g,g.transpose(0,3,4,1,2),rtol=1.e-12,atol=1.e-14)
    assert np.isfinite(w).all()
    return g,w


def project(doc):
    windows={}
    for start in (0,64):
        g,w=arrays(doc,start)
        windows[str(start)]=dict(gram=g[:,:,:6,:,:6],within=w[:,:,:6])
    return dict(doc,windows=windows,methods=list(prior.METHODS))


def supplement(tables,reps=10000):
    # Use prior's two comparisons involving row 5 with the global schedule in that position.
    assert len(tables)==2
    a,z=map(np.stack,zip(*(prior.jack(g,w) for g,w in tables)))
    a,z=a[:,-2:].copy(),z[:,:,-2:].copy()
    assert a.shape==(2,2,5) and z.shape==(2,N,2,5)
    se=np.sqrt((z*z).sum(1))
    varying=se>5.e-13
    assert (np.abs(a[~varying]-1)<1.e-10).all()
    se[~varying]=0
    rng=np.random.default_rng(SEED)
    signs=rng.integers(0,2,(reps,2,N),dtype=np.int8)*2-1
    draw=np.einsum('ran,anpm->rapm',signs,z)
    critical=float(np.quantile(np.abs(draw[:,varying]/se[varying]).max(1),.95,method='higher'))
    results={}
    for l,name in enumerate(ARMS):
        for j,ref in enumerate(('same','phase')):
            info={}
            for k,label in enumerate(MEASURES):
                u,h=a[l,j,k],se[l,j,k]
                info[label]=dict(ratio=u,se=h,interval=[u-critical*h,u+critical*h])
            info['passed']=all(info[m]['interval'][1]<1. for m in ('delta_total','delta_mse'))
            results[f'{name}_global_vs_{ref}']=info
    return dict(seed=SEED,reps=reps,critical=critical,varying=int(varying.sum()),results=results)


def summarize(docs):
    assert len(docs)==2
    for doc,arm in zip(docs,ARMS,strict=True):
        assert doc['methods']==list(METHODS) and doc['method']==arm and doc['count']==N and doc['mode']=='formal'
    out=prior.summarize([project(doc) for doc in docs])
    extra={}
    ix=[0,1,2,3,4,6]
    for start in (0,64):
        tables=[]
        for doc in docs:
            g,w=arrays(doc,start)
            g,w=g[:,:,ix][:,:,:,:,ix],w[:,:,ix]
            tables.append((g,w))
            noise,v,c=prior.parts(g,w)
            extra[f"{doc['method']}_{start}"]=dict(order=noise[:,5].tolist(),total=v[:,5].tolist(),
                signal=c[:,5,5].tolist(),ratios=prior.compute(g,w)[-2:].tolist())
        if start==64:
            out['supplement']=supplement(tables)
    out['global_descriptive']=extra
    out['global_vs']=['same','phase']
    return out


if __name__=='__main__':
    assert len(sys.argv)==3
    docs=[json.loads(Path(x).read_text()) for x in sys.argv[1:]]
    print(json.dumps(summarize(docs),sort_keys=True,allow_nan=False))

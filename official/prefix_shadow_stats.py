"""Keep both earlier comparison families intact. Test 20 additional schedule contrasts."""
import sys,json
from pathlib import Path
import numpy as np
import global_shadow_stats as seven
from clean_shadow_stats import ARMS,N,compute,parts

METHODS=seven.METHODS+('prefix',)


def arrays(d,key,ix):
    v=d['windows'][str(key)]
    g=np.asarray(v['gram'],np.float64)
    w=np.asarray(v['within'],np.float64)
    assert g.shape==(2,N,8,N,8) and w.shape==(2,N,8)
    assert np.isfinite(w).all() and np.isfinite(g).all() and np.all(w>=0)
    assert np.allclose(g,g.transpose(0,3,4,1,2),rtol=1.e-12,atol=1.e-14)
    return g[:,:,ix][:,:,:,:,ix],w[:,:,ix]


def summarize(docs):
    old=[]
    for d,a in zip(docs,ARMS,strict=True):
        assert d['methods']==list(METHODS) and d['method']==a and d['count']==N and d['mode']=='formal'
        window={}
        for j in (0,64):
            g,w=arrays(d,j,list(range(7)))
            window[str(j)]=dict(gram=g,within=w)
        old.append(dict(d,methods=list(seven.METHODS),windows=window))
    ans=seven.summarize(old)
    ix=[0,1,2,3,6,7]
    extra={}
    for j in (0,64):
        tables=[arrays(d,j,ix) for d in docs]
        for arm,(g,w) in zip(ARMS,tables,strict=True):
            noise,v,c=parts(g,w)
            extra[f'{arm}_{j}']=dict(order=noise[:,5].tolist(),total=v[:,5].tolist(),
                signal=c[:,5,5].tolist(),ratios=compute(g,w)[-2:].tolist())
        if j==64:
            # Projection onto six columns puts global in position 4 and prefix in position 5.
            b=seven.supplement(tables)
            b['results']={name.replace('_global_vs_', '_prefix_vs_').replace('_vs_phase','_vs_global'):r
                          for name,r in b['results'].items()}
            ans['prefix']=b
    ans['prefix_descriptive']=extra
    ans['prefix_vs']=['same','global']
    return ans


if __name__=='__main__':
    assert len(sys.argv)==3
    print(json.dumps(summarize([json.loads(Path(f).read_bytes()) for f in sys.argv[1:]]),allow_nan=False,sort_keys=True))

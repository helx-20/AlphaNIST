"""Build and seal the validation-selected laws. Do not read rows 5 and 6 here."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from repeat_law import law,fingerprint,proposal,history,batch,moments,design,choose,LENGTHS

FILES={'repeat112raw.npz':'0810ada3d28b7dd60cbc68dc119114e32c16c2a4f8ccc75bef03cc9fb11803d3',
       'slotSample80.npz':'ddae26063d75884917848085b954b5aeb57aaed55705872fc21daa451e89c850',
       'slotFrame80.npy':'f8e756d65bc18ae2b212341d372edc2e197c446648ef7bb7189510e418298770',
       'slotQ80.npy':'fa1b84112c2d6d102c8fb294db1d1d0117944984d95dee90cc4dcd76c3f653cb'}
PARAMS=dict(loss='poisson',learning_rate=.07,max_iter=100,max_leaf_nodes=15,
            min_samples_leaf=256,early_stopping=False,random_state=112721)


def check(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
        return h.hexdigest()


def source(folder):
    for f,pin in FILES.items():
        assert check(folder/f)==pin,f
    r=np.load(folder/'slotSample80.npz',allow_pickle=False)
    p,q=r['p'],law(r['q'])
    assert p.shape==q.shape==(262144,)
    return p,q,np.load(folder/'repeat112raw.npz',allow_pickle=False)


def fit_predict(x,i,b):
    assert x.ndim==2 and i.shape==b.shape and np.isfinite(b).all()
    z=np.zeros(len(x))
    for sign in (1,-1):
        t=np.maximum(0.,sign*b)
        m=t.mean()
        if m==0.:
            continue
        tree=HistGradientBoostingRegressor(**PARAMS)
        tree.fit(x[i],t/m)
        assert tree.n_iter_==100
        z+=sign*m*np.concatenate([tree.predict(v) for v in np.array_split(x,16)])
    assert np.isfinite(z).all()
    floor=1.e-6*np.abs(b).mean()
    assert floor>0
    return proposal(np.maximum(z,floor)),dict(clamped=int((z<floor).sum()),prediction=fingerprint(z))


def summarize(u,p,q):
    law(u)
    np.testing.assert_allclose(u*(p/u),p,rtol=2e-15,atol=0.)
    return dict(sha=fingerprint(u),mass=float(u.sum()),floor=int((u==.5/u.size).sum()),
                min_Nq=float(u.min()*u.size),max_weight=float((p/u).max()),tv=float(np.abs(u-q).sum()/2))


def run(folder,out):
    p,q,a=source(folder)
    x=np.load(folder/'slotFrame80.npy',mmap_mode='r',allow_pickle=False)
    h=history([batch(a,k) for k in range(3)],q)
    frame=design(p,q,x,h)
    i,_,v,_=batch(a,3)
    b=moments(i,v,q)[:,0]
    validate=batch(a,4)
    n=q.size
    tables={'current':q,'uniform':np.full(n,1/n),'slot':law(np.load(folder/'slotQ80.npy',allow_pickle=False))}
    prev=q
    tree={}
    for m,l in LENGTHS.items():
        pure,pin=fit_predict(frame[:,:l],i,b)
        chosen,info=choose(prev,pure,validate,q)
        tables['pure'+m]=pure
        tree[m]=dict(**info,**pin,tv_previous=float(np.abs(prev-chosen).sum()/2))
        tables[m]=prev=chosen
        print(m,'validation',info['alpha'],fingerprint(chosen),flush=True)
    summary={k:summarize(r,p,q) for k,r in tables.items()}
    meta=dict(files=FILES,params=PARAMS,trees=tree,sklearn=sklearn.__version__,numpy=np.__version__,
              sizes=LENGTHS,history=int(h[0][:,0].sum()),seen=int((h[0][:,0]>0).sum()),
              once=int((h[0][:,0]==1).sum()),train=len(i),negative=int((b<0).sum()),
              validation=len(validate[0]),tables=summary,target=fingerprint(p))
    with (out/'repeatTables112.npz').open('xb') as f:
        np.savez_compressed(f,**tables)
    with (out/'repeatFit112.json').open('x') as f:
        json.dump(meta,f,indent=2,allow_nan=False)
        f.write('\n')
    print(check(out/'repeatFit112.json'))


if __name__=='__main__':
    assert len(sys.argv)==3
    run(*map(Path,sys.argv[1:]))

"""Paired decomposition of the fourth coordinate. One replicate per dual-device pool."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
from turn_chain import TAGS
from turn_scale import schedule

COLS=('momentum','entropy','initial','drift','clip_high','clip_low','clip','offset_clip','actual')


def read(root,part):
    file=root/f'turnChain118{part}.json'
    src=file.read_bytes()
    d=json.loads(src)
    assert d['part']==part and d['columns']==list(TAGS)
    assert d['program']==hashlib.sha256((root/'turn_chain.py').read_bytes()).hexdigest()
    assert d['trace']==hashlib.sha256((root/'turn_scale.py').read_bytes()).hexdigest()
    assert [v['index'] for v in d['rows']]==list(schedule(part))
    assert len({h for r in d['rows'] for h in r['refs']})==2*len(d['rows'])
    allrows,alltotals={},{}
    diag={}
    for name in 'RW':
        data=[r['arms'][name] for r in d['rows']]
        y=np.array([a['joint4'] for a in data])
        t=np.array([a['net'] for a in data])
        n=len(d['rows'])
        assert y.shape==(n,20,9) and t.shape==(n,9,8)
        np.testing.assert_allclose(y.sum(1),t[:,:,3],atol=1e-11)
        for u in (y,t.transpose(0,2,1)):
            assert np.isfinite(u).all()
            np.testing.assert_allclose(u[...,7],u[...,:6].sum(-1)+u[...,8],atol=1e-11)
        allrows[name]=y
        alltotals[name]=t
        diag[name]={k:dict(average=float(np.mean([v['diag'][k] for v in data])),
                           max_abs=max(abs(v['diag'][k]) for v in data))
                    for k in data[0]['diag']}
    return hashlib.sha256(src).hexdigest(),allrows,alltotals,diag


def analyze(y,t):
    a=np.stack((y['W'],y['R'],y['W']-y['R']),axis=1)
    b=np.stack((t['W'],t['R'],t['W']-t['R']),axis=1)
    assert a.shape==(24,3,20,9) and b.shape==(24,3,9,8)
    g=a.sum(2)
    x=np.concatenate([g[:,:,:6],g[:,:,4:6].sum(-1,keepdims=True),g[:,:,6:8]],-1)
    m=x.mean(0)
    raw=x-m
    se=x.std(0,ddof=1)/np.sqrt(len(x))
    assert (se>1e-18).all()
    seed=1187024
    gen=np.random.default_rng(seed)
    h=raw.reshape(24,-1)
    w=gen.standard_normal((10000,24))
    pivot=np.abs(w@(h/np.linalg.norm(h,axis=0))).max(1)
    c=float(np.quantile(pivot,.95))
    tab={}
    for i,k in enumerate(('W','R','W-R')):
        mean=m[i]
        lo=mean-c*se[i]
        hi=mean+c*se[i]
        d=np.stack((mean,se[i],lo,hi),1)
        shift=a[:,i,:,7].sum(1)
        tab[k]=dict(summary=dict(zip(COLS,d.tolist(),strict=True)),negative=int((shift<0).sum()),
                    path=a[:,i].mean(0).tolist(),net=b[:,i].mean(0).tolist(),
                    peak=float(np.abs(a[:,i,:,8]).max()))
    return dict(family=x.shape[1]*x.shape[2],seed=seed,critical=c,draws=len(w),tab=tab)


def main(root):
    pilot=read(root,'pilot')[0]
    src,y,t,d=read(root,'formal')
    return dict(pilot=pilot,source=src,diag=d,terms=TAGS,columns=COLS,**analyze(y,t))


if __name__=='__main__':
    print(json.dumps(main(Path(sys.argv[1])),allow_nan=False,sort_keys=True,separators=(',',':')))

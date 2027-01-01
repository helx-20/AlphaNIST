"""Direct calculations from vectors against the packed Gram method and all 91 contrasts."""
from pathlib import Path
import json,tempfile
import numpy as np
import torch
import ranked_pack as p
import ranked_stats as s


def run():
    torch.set_num_threads(2)
    p.WIDTH=37
    m=p.N
    rng=np.random.default_rng(16801)
    x=rng.normal(size=(m,2,8,2,p.WIDTH)).astype(np.float32)
    x[:,:,:,1]+=rng.normal(0,3,size=(m,1,8,p.WIDTH))
    x[:,:,3,1]*=.55
    z=x.astype(float)
    unit=z[:,:,:,1]/np.linalg.norm(z[:,:,:,1],axis=-1,keepdims=True)
    y=np.concatenate((z,unit[:,:,:,None]),3)
    v=p.combine(torch.from_numpy(x))
    v.update(n=m,part='formal',solver=p.VERSION,actor=p.ORIGIN,screen=p.CERT,law=p.RAW,
             methods=list(p.METHODS),counts=np.zeros((4*m,2,3,5),dtype=int).tolist(),
             rates=np.full((m,2,8,20),.00005).tolist(),files={str(i):f'{i:064x}' for i in range(9*m)})
    s0=.05482359603047371
    a=s0+np.arange(21)*1.e-5
    raw=np.full(20,.15)
    e=-.006/a[:-1]
    g=np.stack((a[:-1],a[1:],raw,raw/2.,np.ones(20),e,raw-e),axis=-1)
    v.update(frozen=np.full((m,8),.15).tolist(),gauge=np.broadcast_to(g,(m,2,8,20,7)).tolist())
    v.update({k:'a'*64 for k in ('initial','launch','log','terminal')})
    with tempfile.TemporaryDirectory() as a:
        f=Path(a)/'check.json'
        f.write_text(json.dumps(v))
        g,w,*_=s.read(f)
        r=s.summarize(f)
        assert r['estimated']==91 and 1.<r['critical']<6.
        np.testing.assert_allclose(r['scale']['overall']['shift'],2.e-4,atol=1.e-12)
        np.testing.assert_allclose(r['scale']['first']['entropy'],-.006/s0,atol=1.e-12)
        np.testing.assert_allclose(r['scale']['rest']['increase'],1.)
        np.testing.assert_allclose(r['scale']['start_rmse'],0.)
        for key in ('part','solver','law','actor','screen','n','initial','launch','files','log','terminal','methods','frozen','gauge'):
            bad=v.copy()
            bad[key]='bad'
            f.write_text(json.dumps(bad))
            try:s.read(f)
            except AssertionError:pass
            else:raise AssertionError(key)
    for j in range(-1,m):
        ix=np.arange(m)!=j
        actual=s.metric(g[:,ix][:,:,:,ix],w[:,ix])
        z=y[ix]
        avg=z.mean(1)
        within=((z[:,0]-z[:,1])**2).sum(-1).mean(0)/2
        total=avg.var(0,ddof=1).sum(-1)+within/2
        cols=np.stack((total[:,0],within[:,1],total[:,1],total[:,1],
                       total[:,2],total[:,2]-within[:,2],within[:,2]),axis=1)
        expected=[]
        for i,l in s.CONTRASTS:
            delta=avg[:,i,1]-avg[:,l,1]
            mat=delta@delta.T
            val=cols[i].copy()
            val[3]+=mat[~np.eye(len(mat),dtype=bool)].mean()
            expected.append(val/cols[l])
        np.testing.assert_allclose(actual,expected,rtol=1.e-10,atol=1.e-11)
    print('91 estimates x 49 panels, 14 provenance tests',r['critical'])


if __name__=='__main__':
    run()

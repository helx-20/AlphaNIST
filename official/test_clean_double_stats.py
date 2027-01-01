"""Direct calculations from vectors against the packed Gram method and all 49 contrasts."""
from pathlib import Path
import json,tempfile
import numpy as np
import torch
import clean_double_pack as p
import clean_double_stats as s


def run():
    torch.set_num_threads(2)
    p.WIDTH=37
    m=p.N
    rng=np.random.default_rng(16801)
    x=rng.normal(size=(m,2,5,2,p.WIDTH)).astype(np.float32)
    x[:,:,:,1]+=rng.normal(0,3,size=(m,1,5,p.WIDTH))
    x[:,:,3,1]*=.55
    z=x.astype(float)
    unit=z[:,:,:,1]/np.linalg.norm(z[:,:,:,1],axis=-1,keepdims=True)
    y=np.concatenate((z,unit[:,:,:,None]),3)
    v=p.combine(torch.from_numpy(x))
    v.update(n=m,part='formal',solver=p.VERSION,actor=p.ORIGIN,screen=p.CERT,law=p.RAW,
             methods=list(p.METHODS),counts=np.zeros((2*m,2,3,5),dtype=int).tolist(),
             rates=np.full((m,2,5,20),.00005).tolist(),files={str(i):f'{i:064x}' for i in range(5*m)})
    v.update({k:'a'*64 for k in ('initial','launch','log','terminal')})
    with tempfile.TemporaryDirectory() as a:
        f=Path(a)/'check.json'
        f.write_text(json.dumps(v))
        g,w,*_=s.read(f)
        r=s.summarize(f)
        assert r['estimated']==49 and 1.<r['critical']<6.
        for key in ('part','solver','law','actor','screen','n','initial','launch','files','log','terminal','methods'):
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
    print('49 estimates x 25 panels, 12 provenance tests',r['critical'])


if __name__=='__main__':
    run()

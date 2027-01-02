"""Verify the estimators using tiny vector replay logs and independent between-batch products."""
import numpy as np
import torch,hashlib,copy
import norm_round_pack as p
from norm_round_stats import unpack,moments,estimate,metric,CONTRASTS,N

def mock():
    rng=np.random.default_rng(14497)
    shape=(N,2,9,20)
    a=rng.normal(0,.006,shape)
    mass=np.ones(shape)
    mass[:,:,2::3,:]+=rng.uniform(-.1,.1,(N,2,3,20))
    q=.05482359603047371*np.exp(np.cumsum(a,axis=-1))
    r=q.copy()
    r[:,:,:,1:]=q[:,:,:,:-1]
    r[:,:,:,0]=.05482359603047371
    ent=-np.repeat([0.,.0024,.006],3)[None,None,:,None]*mass/r
    pol=rng.standard_normal(shape)
    raw=ent+pol
    y=rng.normal(size=(N,2,9,2,12)).astype('f')
    p.WIDTH=12
    H=lambda i:hashlib.sha256(str(i).encode()).hexdigest()
    doc=dict(methods=list(p.METHODS),part='formal',n=N,solver=p.VERSION,actor=p.ORIGIN,
        screen=p.CERT,law=p.RAW,launch=H('a'),initial=H('b'),log=H('c'),terminal=H('d'),
        files={str(i):H(i) for i in range(3*N)},rates=(r*.0001).tolist(),
        gauge=np.stack([r,q,raw,.8*raw,mass,ent,pol],-1).tolist(),
        errors=np.zeros((64,3)).tolist(),counts=np.zeros((N,2,3,5),int).tolist(),
        **p.combine(torch.tensor(y)))
    return doc,y.astype('d')


def run():
    doc,y=mock()
    g,w,x,h=unpack(doc)
    a,b,c,r=moments(g,w)
    np.testing.assert_allclose(a,b+c)
    ref=np.mean(y,axis=1)
    rows,cols=np.where(~np.eye(N,dtype=bool))
    product=lambda z:np.sum(z[rows]*z[cols],axis=-1).mean(0)
    variance=np.sum(y**2,axis=-1).mean((0,1))-product(ref)
    np.testing.assert_allclose(variance,a.T)
    np.testing.assert_allclose(np.sum((y[:,0]-y[:,1])**2,-1).mean(0)/2,b.T)
    point=metric(g,w,x.sum(-1))
    for k,(i,j) in enumerate(CONTRASTS):
        shift=product(ref[:,i,1]-ref[:,j,1])
        np.testing.assert_allclose(point[k,:3],[variance[i,0]/variance[j,0],
            variance[i,1]/variance[j,1],(variance[i,1]+shift)/variance[j,1]])
        np.testing.assert_allclose(point[k,3],(x[:,i]-x[:,j]).sum(1).mean())
    results,crit,active=estimate(g,w,x.sum(-1))
    assert len(results)==9 and active==36 and 1.9<crit<4.
    for k in range(8):
        v=copy.deepcopy(doc)
        if k==0:v['gram'][0][0][0][1][2]+=1
        if k==1:v['length'][1][1][1][1]+=1
        if k==2:v['gauge'][0][1][1][1][1]+=1
        if k==3:v['gauge'][1][0][2][1][5]+=.1
        if k==4:v['counts'][0][1][2][0]=1
        if k==5:v['rates'][1][1][1][1]=-1.
        if k==6:v['errors'][0][1]=.1
        if k==7:v['methods'].reverse()
        try:unpack(v)
        except AssertionError:continue
        raise AssertionError(k)
    print('ROUND_36_OK',crit)
if __name__=='__main__':run()

"""Closed-form fit vs explicit ordered pairs and mean over every subset of eight windows."""
import itertools
import numpy as np
import torch
import trace_mix as m


def test():
    torch.set_num_threads(1)
    rng=np.random.default_rng(9752)
    n=12
    p=17
    shapes=((3,4),(5,))
    moment=rng.normal(size=p)
    moment[:4]=0.
    eye=np.eye(p)
    for i in (4,8):
        u=moment[i:i+4]
        eye[i:i+4,i:i+4]=np.outer(u,u)/(u@u)
    x=rng.normal(size=(n,3,p))+rng.normal(size=(1,3,p))
    y=x@eye
    bases=(x,np.concatenate((y,x-y),axis=1))
    t=torch.as_tensor
    model=m.collect(t(x),shapes,t(moment))
    out=m.apply(t(x),n,shapes,t(moment),model['law'])
    for j,(name,w) in enumerate(zip(m.ARMS,bases,strict=True)):
        s,k,h=m.stats(model['moments'][name],n)
        cross=np.mean([a@b.T for i,a in enumerate(w) for l,b in enumerate(w) if i!=l],0)
        np.testing.assert_allclose(cross,k,atol=1.e-11)
        versus=np.mean([np.mean(z,0)@np.mean(z,0).T for z in itertools.combinations(w,8)],axis=0)
        np.testing.assert_allclose(versus,h,atol=1.e-11)
        e=np.array([1.,0.,0.]*(j+1))
        a=e@k@e
        r=k@e
        system=np.block([[h,r[:,None]],[r[None,:],np.zeros((1,1))]])
        c=np.linalg.solve(system,np.r_[np.zeros(len(e)),a])[:-1]
        np.testing.assert_allclose(c,model['law'][name]['coeff'],atol=1.e-10)
        np.testing.assert_allclose(out[j+1].numpy(),c@w,atol=1.e-10)
        np.testing.assert_allclose(c@r,a,atol=1.e-10)
        z=c@w
        err=np.mean([u@v for i,u in enumerate(z-x[:,0]) for l,v in enumerate(z-x[:,0]) if i!=l])
        np.testing.assert_allclose(err+z.var(0,ddof=1).sum()/8,model['law'][name]['loss'],atol=1.e-10)
    np.testing.assert_allclose(out[0],x[:,0])
    scale=np.exp(rng.normal(size=p))
    g=m.gram(out,t(scale),3)
    for j,v in enumerate((out.numpy(),out.numpy()*scale)):
        for i,(a,b) in enumerate(((0,0),(0,1),(1,1),(0,2),(2,2))):
            np.testing.assert_allclose(g[j,i],v[a]@v[b].T,atol=1.e-10)
    bad={k:v.copy() for k,v in model['moments'].items()}
    bad['axis']['same']=np.asarray(bad['axis']['same']).copy()
    bad['axis']['same'][0,3]=bad['axis']['same'][3,0]=10.
    try:
        m.fit(bad,n)
    except AssertionError:
        pass
    else:
        raise AssertionError('silently accepted an overlap')
    y=rng.normal(size=(192,3,p))+rng.normal(size=(1,3,p))
    o=m.apply(t(y),len(y),shapes,t(moment),model['law'])
    pairs=m.packed(m.gram(o,t(scale)))
    stats=m.analyze(pairs,71)
    assert stats['family']==38 and stats['seed']==95261231
    for z,v in zip(stats['scales'].values(),(o.numpy(),o.numpy()*scale),strict=True):
        s=v.var(1,ddof=1).sum(1)
        for j,name in enumerate(m.ARMS):
            np.testing.assert_allclose(z[name+'_R']['value'],s[j+1]/s[0],atol=2.e-12)
    print('OK trace mixture: subset means, KKT, two metrics and all 38 comparisons')


if __name__=='__main__':
    test()

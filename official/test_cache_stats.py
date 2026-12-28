"""Independently evaluate the two-arm traces with explicit permutation and batch indexing."""
import numpy as np
from cache_stats import moments,scores,simultaneous


def trial():
    rng=np.random.default_rng(982001)
    n=13
    mu=rng.normal(size=(3,1,31))*.7
    x=rng.normal(size=(n,3,2,31))+mu
    x[:,:,1]*=.83
    u=x[:,2,:,None,:]+rng.normal(size=(n,2,2,31))*.54
    x[:,2]=u.mean(2)
    w=((u[:,:,0]-u[:,:,1])**2).sum(2)*.5
    s=rng.uniform(.2,4.,size=(n,2))
    rows=[]
    for j,p in enumerate(x):
        rows.append(dict(self=p@p.transpose(0,2,1),other=p@(x.sum(0)-p).transpose(0,2,1),
                         order=w[j],shuffle=s[j]))
    estimates=moments(rows)
    v,c,q,d=estimates
    out,missing,levels=scores(*estimates)
    assert len(out)==20 and not missing
    for h in range(n+1):
        idx=np.where(np.arange(n)!=h-1)[0]
        l=len(idx)
        prod=sum(np.einsum('abk,ack->abc',x[i],x[j]) for i in idx for j in idx if i!=j)/(l*(l-1))
        np.testing.assert_allclose(c[h],prod,atol=1.e-11)
        expected=np.square(x[idx]).sum(3).mean(0)
        expected[2]=np.square(u[idx]).sum(3).mean((0,2))
        expected-=np.diagonal(prod,axis1=-2,axis2=-1)
        np.testing.assert_allclose(v[h],expected)
        np.testing.assert_allclose(d[h],w[idx].mean(0))
        np.testing.assert_allclose(q[h],s[idx].mean(0))
        shift=sum((x[i,:,1]-x[i,:,0])*(x[j,:,1]-x[j,:,0]) for i in idx for j in idx if i!=j).sum(1)/(l*(l-1))
        for j,k in ((0,'sweep'),(2,'update')):
            np.testing.assert_allclose(out[k+'_error'][h],(expected[j,1]+shift[j])/expected[j,0]-1)
            np.testing.assert_allclose(out[k+'_shift'][h],shift[j]/expected[j,0])
            a=out[k+'_projection'][h]+1
            orth=sum((x[i,j,1]-a*x[i,j,0])@(x[l2,j,1]-a*x[l2,j,0]) for i in idx for l2 in idx if i!=l2)
            np.testing.assert_allclose(out[k+'_orthogonal'][h],orth/(l*(l-1)*expected[j,0]),atol=1e-12)
        mini=expected[0]+s[idx].mean(0)
        np.testing.assert_allclose(out['mini_error'][h],(mini[1]+shift[0])/mini[0]-1)
        np.testing.assert_allclose(out['mini_permuted'][h],expected[1,1]/expected[1,0]-1)
    a=simultaneous(out,missing)
    assert a['critical']>1.96 and a['family']==20 and a['paired']==13
    for name,x in out.items():
        se=np.std(x[1:],ddof=1)*(n-1)/np.sqrt(n)
        np.testing.assert_allclose(se,a['items'][name]['se'])
    c[3,0,0,0]=-1.
    c[0,2,0,0]=0.
    out,missing,_=scores(v,c,q,d)
    assert len(missing)==4 and len(out)==16
    z=simultaneous(out,missing)
    assert not z['gate']['sweep']['direction'] and not z['gate']['update']['direction']
    print('Verified paired products, direct one-update sums, 20 joint contrasts, all 13 deletions, direction guards')


if __name__=='__main__':
    trial()

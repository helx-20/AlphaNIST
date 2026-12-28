import numpy as np
import torch
from energy_select import terms
from subset_feature import kernel
from subset_select import select,features,multipliers
from subset_config import TUNING


def test():
    rng=np.random.default_rng(940)
    t,n=32,192
    z=rng.normal(size=(4*n,13))
    power=t*np.square(z).sum(1)+300*rng.random(4*n)
    c=rng.permutation(len(z)).reshape(4,n)
    # Equal auxiliary rows allow exchanges. Include multiple failures in a clip.
    aux=np.broadcast_to([32.,0.,12.,6.,7.,8.,5.,6.],(len(z),8)).copy()
    f=rng.choice([0,1,2],len(z),p=[.83,.12,.05])
    fw=f*rng.choice([.7,.9,1.3],size=len(f))
    orig=torch.from_numpy(z.copy())
    K=kernel(orig,'cpu')
    np.testing.assert_array_equal(orig.numpy(),z)
    v,scale,cost=terms(z,power,t)
    np.testing.assert_allclose(v@v.T,K,rtol=1e-8,atol=1e-10)
    for f,w in [(f,fw),(np.zeros_like(f),np.zeros_like(fw)),(np.ones_like(f),np.ones_like(fw))]:
        out,stats=select(K,z,power,t,aux,f,w,c,119,**TUNING)
        assert stats['settings']==TUNING
        assert sum(g['swaps'] for g in stats['groups'])>20
        for q in range(4):
            assert np.array_equal(np.sort(f[c[q]]),np.sort(f[out[q]]))
            assert len(np.unique(out[q]))==n
            for a in (w,w**2):
                assert abs(a[c[q]].sum()-a[out[q]].sum())<=.01000001*a[c[q]].sum()
        def direct(x):
            d=v[x].sum(1)
            h=scale*TUNING['alpha']*np.square(d).sum()
            j=scale*TUNING['beta']*np.square(d.sum(0)).sum()/4
            loss=cost[x].sum()
            for start,ids in zip(c,x,strict=True):
                shift=multipliers(features(aux,t,f,w,start)[0],cost,f,start)
                loss+=shift[ids].sum()-shift[start].sum()
            mult=np.bincount(x.ravel(),minlength=len(z))
            r=TUNING['reg']*cost@np.square(mult-1)
            return [h,j,loss,r,h+j+loss+r]
        np.testing.assert_allclose(direct(c),stats['trace'][0],atol=1.e-8)
        np.testing.assert_allclose(direct(out),stats['trace'][-1],atol=1.e-8)
        assert (np.diff(np.asarray(stats['trace'])[:,-1])<=1e-8).all()
        new,check=select(K,z,power,t,aux,f,w,c,119,**TUNING)
        assert stats==check and np.array_equal(new,out)
    print('three failure histograms, exact objective, swaps, counts, dual costs, reproducibility passed')


if __name__=='__main__':
    torch.set_num_threads(2)
    test()

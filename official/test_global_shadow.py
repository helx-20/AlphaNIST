"""Cross-check all six original selections and both families of resampling statistics."""
import numpy as np
from pathlib import Path
import torch
import sys
import clean_schedule as ref
from global_order import expand,activate
import global_shadow_stats as extra
import clean_shadow_pack as pack
import clean_shadow_stats as old

torch.set_num_threads(2)


def trajectories():
    for n in (280,131072):
        seed=973157
        torch.manual_seed(seed)
        v=torch.randn(n//4,4,7,dtype=torch.float64)
        w=.01+torch.rand(n,dtype=torch.float64)
        g=v@v.mT
        order=torch.randperm(n)
        a,f=ref.arrange(g,w,order,seed+4)
        saved=torch.get_rng_state().clone()
        b,x=expand(g,w,order,seed)
        assert torch.equal(saved,torch.get_rng_state())
        assert tuple(b)==tuple(a)+('global',)
        for k,(ids,y) in a.items():
            assert torch.equal(b[k][0],ids) and torch.equal(b[k][1],y)
        assert torch.equal(f,x)
        picks,mass=b['global']
        assert picks.shape==(20,n//4)
        hits=torch.bincount(picks.flatten(),minlength=n)
        assert hits.min()>0 and hits.max()<=20
        torch.testing.assert_close(mass.double()*hits/5.,w,rtol=1.e-7,atol=0.)
        print('preserved',n,'rows')
    import clean_shadow
    activate()
    assert clean_shadow.ARMS==tuple(b)
    import clean_entry
    clean_entry.build(Path(sys.argv[1])/'train.py')


def ratios(v,ix):
    # Direct double-precision vector calculation, independent of the stored inner products.
    n=len(v)
    def each(j):
        a=v[:,:,j]
        avg=a.mean(1)
        w=np.mean(np.sum((a[:,0]-a[:,1])**2,axis=2),axis=0)/2
        var=avg.var(axis=0,ddof=1).sum(axis=1)+w/2
        return w,var,avg[:,1]
    w,t,x=each(6)
    old_w,old_t,y=each(ix)
    d=x-y
    bias=(np.linalg.norm(d.sum(0))**2-np.linalg.norm(d)**2)/(n*(n-1))
    return np.array([w[0]/old_w[0],t[0]/old_t[0],w[1]/old_w[1],t[1]/old_t[1],(t[1]+bias)/old_t[1]])


def stats():
    pack.WIDTH=37
    rng=np.random.default_rng(113328)
    docs=[]; base=[]; raw=[]
    for arm in old.ARMS:
        windows={}; direct={}
        for j in ('0','64'):
            x=torch.tensor(rng.normal(size=(24,2,7,2,37)),dtype=torch.float32)
            windows[j]=pack.combine(x)
            z=x.double().numpy()
            av=z[:,:,:6].mean(axis=1).transpose(2,0,1,3).reshape(2,24*6,37)
            q=z[:,0,:6]-z[:,1,:6]
            direct[j]=dict(gram=(av@av.transpose(0,2,1)).reshape(2,24,6,24,6),
                           within=(q*q).sum(3).transpose(2,0,1)*.5)
        docs.append(dict(method=arm,windows=windows,count=24,methods=list(extra.METHODS),mode='formal'))
        base.append(dict(docs[-1],windows=direct,methods=list(old.METHODS)))
        raw.append(z)
    q=extra.summarize(docs)
    p=old.summarize(base)
    assert set(q['main']['results'])==set(p['main']['results'])
    np.testing.assert_allclose(q['main']['critical'],p['main']['critical'],rtol=1.e-11)
    for label,r in p['main']['results'].items():
        for k in old.MEASURES:
            a,b=r[k],q['main']['results'][label][k]
            np.testing.assert_allclose([a['ratio'],a['se'],*a['interval']],[b['ratio'],b['se'],*b['interval']],rtol=1.e-11,atol=1.e-12)
    for arm,v in zip(old.ARMS,raw):
        for i in (0,4):
            r=q['supplement']['results'][f'{arm}_global_vs_{old.METHODS[i]}']
            vals=ratios(v,i)
            leave=np.stack([ratios(np.delete(v,j,axis=0),i) for j in range(len(v))])
            se=leave.std(0)*np.sqrt(len(v)-1)
            for k,name in enumerate(old.MEASURES):
                np.testing.assert_allclose([r[name]['ratio'],r[name]['se']],[vals[k],se[k]],rtol=1.e-11)
    print('matched 60 + 20',q['main']['critical'],q['supplement']['critical'])


if __name__=='__main__':
    trajectories()
    stats()

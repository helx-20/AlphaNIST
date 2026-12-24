"""Old card layout, exact positive cutoff, adversarial order, no overlap, every extra used."""
import torch
import numpy as np
from cycle_recheck import select,columns,COST,FULL,CAPS,REF
from cycle_expand import select as original


def test():
    torch.manual_seed(718)
    order=torch.randperm(FULL)
    w=torch.rand(FULL)+.1
    pred=torch.rand((FULL,2),dtype=torch.double)*500+1
    z=columns(w,pred)
    torch.testing.assert_close(z[:,0],w.double()**2*pred[:,0]-COST*pred[:,1])
    torch.testing.assert_close(z[:,1],w.double()**2*pred[:,0]/pred[:,1].clamp_min(8.))
    for n in (0,1,23,24,25,48,95,96,119,120,121,3840):
        active=torch.zeros(FULL,dtype=torch.bool)
        active[order[:2*REF+n]]=True
        pool=order[2*REF:2*REF+n]
        e=pred[:,1]
        tie=z.clone()
        tie[:,0]=1.
        tie[:,1]=1.
        opposite=tie.clone()
        opposite[pool,0]=torch.arange(n,dtype=z.dtype)+1.
        zero=tie.clone()
        zero[:,0]=0.
        for score in (z,tie,opposite,zero):
            x=select(order,active,score,e)
            y=original(order,active,score[:,1:],e)
            k=min(n,96)
            assert torch.equal(x.source[:k],y.source)
            assert torch.equal(x.destination[:k],y.destination)
            assert torch.equal(x.use[:k,:3],y.use) and not x.use[k:,:3].any()
            assert len(x.source.unique())==len(x.source)==len(x.destination.unique())
            assert torch.equal(x.estimated,e[x.source])
            assert x.use.any(1).all()
            t=pool.numpy()
            v=score.numpy()
            ids=t[np.argsort(-v[t,0],kind='stable')[:24]]
            wanted=ids[v[ids,0]>0]
            np.testing.assert_array_equal(np.sort(wanted),np.sort(x.source[x.use[:,3]].numpy()))
            if score is opposite:
                assert len(x.source)==min(120,n)
            if score is zero:
                assert not x.use[:,3].any()
    print('120-lane union incl. ties, positive cutoff, empty sets and original order checked')


if __name__=='__main__':
    test()

"""Independently rebuild bins, selected IDs, empty slots, ties and positive support."""
import torch
import numpy as np
import os,json
from pathlib import Path
from cycle_rule import FULL,MAX,REF
from fork_calibrate import predict,GAIN,STEP
from cycle_price import columns,select,COST


def check():
    torch.set_num_threads(2)
    source=os.environ.get('FORK_PRICE')
    fee=json.loads((Path(source) if source else Path(__file__).with_name('forkPrice76.json')).read_bytes())
    rng=np.random.default_rng(71361)
    pat=rng.uniform([40.,1.],[24000.,350.],size=(FULL,2))
    origin=rng.uniform(.0003,2.09,FULL)
    boundary=np.asarray([(g,d) for g in GAIN for d in STEP])
    pat[:len(boundary)]=boundary
    origin[:len(boundary)]=1
    grid=columns(torch.tensor(origin),torch.tensor(pat))
    x=pat.copy()
    x[:,0]*=origin**2
    y,_=predict(x,fee['partitions']['combined'])
    z=np.c_[x[:,0]-COST*x[:,1],y[:,0]-COST*y[:,1],y[:,0]/np.maximum(8.,y[:,1]),
            x[:,0]/np.maximum(8.,x[:,1])]
    np.testing.assert_allclose(grid.numpy(),z,atol=2.e-11,rtol=1.e-12)
    for n in (0,1,19,24,25,800,FULL-2*REF):
        o=torch.from_numpy(rng.permutation(FULL))
        a=torch.zeros(FULL,dtype=torch.bool)
        alive=o[2*REF:2*REF+n]
        a[alive]=True
        for q in (grid,torch.zeros_like(grid),grid.new_tensor([-1.,1.,0.,1.]).expand_as(grid)):
            out=select(o,a,q,a.double())
            w=out.source.numpy()
            assert np.array_equal(w,np.unique(w)) and out.eligible==n
            assert torch.equal(out.destination,o[REF:REF+len(w)])
            assert np.array_equal(np.sort(alive.numpy()[:MAX]),w[out.use[:,0].numpy()])
            for i,u in enumerate(q.numpy().T):
                idx=alive.numpy()
                b=idx[np.argsort(-u[idx],kind='stable')[:MAX]]
                np.testing.assert_array_equal(np.sort(b[u[b]>0]),w[out.use[:,1+i].numpy()])
    print('costs, bins, negative and zero scores, varying caps and ties passed')


if __name__=='__main__':
    check()

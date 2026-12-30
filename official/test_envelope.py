"""Check all command indexes on two different lanes, plus joint safety/success flags."""
import numpy as np
import torch
from envelope_replay import expand,pattern,orders
from envelope_check import summarize,table
from guard import limits,execute


def tests():
    torch.set_num_threads(1)
    q,types=pattern()
    mask=torch.tensor(types)
    grid=q[(mask>0)&(mask<4)].flatten(0,1)
    assert len(grid.unique(dim=0))==512 and (grid.abs().max(1).values>0).all()
    bits=(q[mask==1].reshape(-1,7)>0).long()@(2**torch.arange(7))
    assert torch.equal(bits,torch.arange(128))
    assert (q[mask==2].abs()<1).all() and (q[mask==3].abs()<.1).all()
    rng=np.random.default_rng(124)
    dest=torch.tensor(rng.choice(2560,400,replace=False))
    lo=limits('cpu',.9)
    for shift in (0,3):
        for mode in ('open','close'):
            for i in range(len(mask)):
                a=expand(q[i],shift,mode,dest,lo)
                assert torch.equal(a,execute(a,lo))
                b=dest.view(50,8)[:,(torch.arange(8)+shift)%8]
                torch.testing.assert_close(a[b,:7],(q[i]*lo).expand(50,8,7),rtol=0,atol=0)
                assert (a[:,7]==(1 if mode=='open' else -1)).all()
    for stage in ('pilot','formal'):
        band=mask[list(orders(stage))].numpy()
        z=rng.integers(0,2,(50,len(band),2,8,2,6)).astype(float)
        z[...,4]=50+z[...,1]*.1
        z[...,5]=1+z[...,0]*.1
        names=list(map(str,range(50)))
        res=table(names,z,band,dict(phase=stage))
        for j,k in enumerate(names):
            masks=z[j,1:-1].reshape(-1,2,6)
            count=[0]*3
            for pair in masks:
                count[sum(int(not any(a[:3]) and a[3]) for a in pair)]+=1
            assert count==res['cases'][k]['all']['pairs']['success']
        print(stage,'OK',len(masks),len(names))
    z[0,1,0,0,1,4]=50.1 if z[0,1,0,0,1,1]==0 else 50
    try:
        summarize(z[0].reshape(-1,2,6))
    except AssertionError:
        print('force mismatch rejected')
    else:
        raise AssertionError


if __name__=='__main__':
    tests()

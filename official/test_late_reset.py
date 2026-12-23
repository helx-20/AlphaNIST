"""Independent endpoint, no-failure, delayed-history and extreme-weight checks."""
import numpy as np
import torch

from late_reset import LATE,retained,cutoff,reference
from online_report import verify
from online_starts import options,propose
from search_trial import Trial
from target_reset import probabilities
from test_online_starts import test as simulate,reject


def test():
    torch.set_num_threads(1)
    lengths=torch.tensor([1,2,5,6,16,17,349,350,350,350])
    y=torch.tensor([3]*8+[2,1])
    cells=torch.tensor([0,1,2,3,4,0,1,2,3,4])
    p,_=probabilities(cells)
    assert len(LATE)==6
    for m,(k,a,h) in LATE.items():
        assert options(m)==(a,h*32) and k==cutoff(m)
        assert Trial(m,66,1000).arm=='control'
        hit=retained(lengths,y,m)
        assert hit.tolist()==[z>k for z in [1,2,5,6,16,17,349,350]]+[False,False]
        reject(lambda:retained(lengths-1,y,m))
        reject(lambda:retained(lengths.clamp_max(349),y,m))
        old=torch.stack((lengths,torch.ones_like(y),y>=2,y==3),dim=1).double()
        early=(y==3)&(lengths<=k)
        f=old[:,:3].clone()
        f[:,2]=hit
        for scale in (0.,.41,500000.):
            q=propose(cells,f*scale,m)
            base=propose(cells,f*scale,'latehazard')
            torch.testing.assert_close(q,p+2*a*(base-p),rtol=1.e-12,atol=1.e-15)
            alt=reference(cells.numpy(),old.numpy()*scale,early.numpy()*scale,m)
            np.testing.assert_allclose(q.numpy(),alt,atol=1.e-15,rtol=1.e-12)
            assert (q>=(1.-a)*p).all()
        result,coverage=simulate(method=m)
        windows,expected=verify(0,result,coverage,64,method=m)
        assert [w['first'] for w in windows]==[0,1950,3550]
        assert sum(w['failed'] for w in windows)==len(expected)
        reject(lambda:verify(0,result,coverage,64,method='latehazard'))
    print('LATE_RESET_OK')


if __name__=='__main__':
    test()

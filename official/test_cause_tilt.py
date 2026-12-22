"""Verify cut points, smoothing, reset chronology, and unchanged terminal counts."""
import numpy as np
import torch

from cause_tilt import TILTS,mass,reference
from online_starts import propose
from online_report import verify
from search_trial import Trial
from test_online_starts import test as simulate,reject


def check():
    torch.set_num_threads(1)
    steps=torch.tensor([1,5,6,349,350,350,350,73])
    y=torch.tensor([3,3,3,3,3,2,1,1])
    cells=torch.tensor([0,5,1,2,3,4,9,14])
    hist=torch.stack((steps,torch.ones_like(y),y>=2,y==3),dim=1).double()
    early=(y==3)&(steps<=5)
    for name,(e,l,t) in TILTS.items():
        assert Trial(name,114,1000).arm=='control'
        w=mass(steps,y,name)
        assert w.tolist()==[e,e,l,l,l,t,0.,0.]
        h=hist[:,:3].clone()
        h[:,2]=w
        for f in (0.,.53,100.):
            q=propose(cells,h*f,name)
            test=reference(cells.numpy(),hist.numpy()*f,early.numpy()*f,name)
            np.testing.assert_allclose(q.numpy(),test,rtol=1.e-12,atol=1.e-15)
            np.testing.assert_allclose(np.bincount(cells.numpy()%5,q.numpy()),.2,atol=1.e-12)
        a,b=simulate(method=name)
        windows,rows=verify(0,a,b,64,method=name)
        assert [z['first'] for z in windows]==[0,1950,3550]
        assert sum(z['failed'] for z in windows)==len(rows)
        assert sum(z['safety'] for z in windows)==int(rows[:,3].sum())
        reject(lambda:verify(0,a,b,64,method='history'))
        reject(lambda:mass(steps-1,y,name))
        reject(lambda:mass(steps.clamp_max(349),y,name))
    print('CAUSE_TILT_OK')


if __name__=='__main__':
    check()

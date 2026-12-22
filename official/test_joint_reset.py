"""Unequal task catalogs and a synchronized proposal replay."""
import torch

from joint_reset import JOINT,reference
from online_starts import propose
from online_report import verify
from search_trial import Trial
from target_reset import probabilities
from test_online_starts import test as simulate,reject


def shares(cells,law):
    return torch.zeros(5,dtype=torch.float64).scatter_add_(0,cells.long()%5,law)


def check():
    torch.set_num_threads(1)
    # First two tasks have the same smoothed mean risk and length, unequal dispersion.
    c=torch.tensor([0,5,1,6,2,3,8,13,4,9,14,19],dtype=torch.int32)
    p,_=probabilities(c)
    h=torch.zeros(len(p),3,dtype=torch.float64)
    h[:,0]=6400
    h[:,1]=100
    h[:,2]=torch.tensor([5,5,0,10,0,11,5,8,20,60,80,100])
    h[-2:,0]=10000
    laws={}
    for m in JOINT:
        assert Trial(m,106,1000).arm=='control'
        for prev in (h*0,h,h*.43):
            q=propose(c,prev,m)
            independent=torch.from_numpy(reference(c.numpy(),prev.numpy(),m))
            torch.testing.assert_close(q,independent,rtol=1.e-12,atol=1.e-15)
            if not prev.any():
                torch.testing.assert_close(q,p,rtol=1.e-12,atol=1.e-15)
            assert (q>=p*.5).all()
            torch.testing.assert_close(shares(c,q*(p/q)),torch.full((5,),.2,dtype=q.dtype))
            if m=='bytask':
                for j in range(5):
                    assert q[c%5==j].unique().numel()==1
        laws[m]=q
        a,coverage=simulate(method=m)
        windows=verify(0,a,coverage,64,method=m)[0]
        assert len(windows)==3 and all(abs(sum(r['task_mass'])-1)<1e-12 for r in windows)
        assert max(windows[-1]['task_mass'])>.2
        reject(lambda:verify(0,a,coverage,64,method='history'))
    for name in ('bytask','jointfail'):
        t=shares(c,laws[name])
        assert t[0]>t[1] and t[-1]>t[0]
    torch.testing.assert_close(shares(c,laws['jointfail']),shares(c,laws['bytask']),rtol=1e-12,atol=1e-15)
    assert 0<laws['jointfail'][2]<laws['jointfail'][3]
    assert len(set(q[-1].item() for q in laws.values()))==4
    print('JOINT_RESET_OK')


if __name__=='__main__':
    check()

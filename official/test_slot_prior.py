"""Check unequal start-type frequencies and time of issue on delayed proposals."""
from copy import deepcopy
import torch

from online_report import verify
from online_starts import propose,options
from search_trial import Trial
from slot_prior import reference,PRIORS
from target_reset import probabilities
from test_online_starts import test as simulate,reject


def test():
    torch.set_num_threads(1)
    cells=torch.tensor([0]*119+[5,5]+[1,2,3,4]*8+[31,32,33,34])
    i=torch.arange(len(cells))
    task=cells%5
    length=(i%23+1).double()
    n=(i%21).double()
    f=torch.where((cells==0)|(i%4!=0),0.,n)
    h=torch.stack((n*length,n,f),1)
    p,_=probabilities(cells)
    for name in PRIORS:
        assert options(name)==(.5,9600)
        for s in [66,966,98,100]:
            t=Trial(name,s,128 if s==966 else 1000)
            assert t.arm=='control' and (s==966 or t.control.name=='ordinary') and t.entropy==0
        for hist in (h,torch.zeros_like(h)):
            q=propose(cells,hist,name)
            assert (q>=.5*p).all()
            torch.testing.assert_close(q,torch.from_numpy(reference(cells.numpy(),hist.numpy(),name)),
                                       atol=1.e-15,rtol=1.e-12)
            if not hist.any():
                torch.testing.assert_close(p,q)
                assert abs(q[cells==5].sum().item()-.2*2/121)<1.e-14
            assert q[cells==5].sum()<=.1+.1*2/121
            for j in range(5):
                assert abs(q[task==j].sum().item()-.2)<1e-12
        result,coverage=simulate(method=name)
        altered=deepcopy(result)
        altered['draw_summary']['proposal']='history'
        reject(lambda:verify(0,altered,coverage,len(result['first']),method=name))
    # Isolate duration dependence with equal observed rates.
    cells=torch.arange(10)%5
    n=torch.full((10,),10000.,dtype=torch.float64)
    tr=torch.stack((n*torch.arange(1,11),n,.1*n),1)
    a=propose(cells,tr,'cell')
    b=propose(cells,tr,'softcost')
    assert (a[:5]>b[:5]).all() and (b[:5]>.1).all()
    print('SLOT_PRIOR_OK')


if __name__=='__main__':
    test()

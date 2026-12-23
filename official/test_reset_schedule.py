from copy import deepcopy
import torch

from online_starts import options,propose
from reset_schedule import SCHEDULE,fraction,check_fraction,record
from risk_bands import reference,groups
from target_reset import probabilities
from test_online_starts import reject


def test():
    torch.set_num_threads(1)
    cells=torch.arange(8192)%35
    g=torch.Generator().manual_seed(2019)
    probs=torch.randn(8192,3,generator=g).softmax(-1)
    info=dict(groups=groups(cells,probs,'bandtotal'),probabilities=probs)
    n=torch.arange(len(cells)).double()%105
    cost=1+torch.arange(len(cells))%350
    h=torch.stack((n*cost,n,n*(n%11==0)),1)
    uniform,_=probabilities(cells)
    high=propose(cells,h,'bandtotal',info)
    assert not torch.equal(uniform,high)
    assert options('bandlight')==(.25,9600) and options('bandheavy')==(.75,9600)
    assert options('bandfront')==options('bandback')==(.5,9600)
    for m,(a,b) in SCHEDULE.items():
        reject(lambda:propose(cells,h,m,info))
        reject(lambda:propose(cells,h,m,info,refresh=0))
        reject(lambda:propose(cells,h,m,info,refresh=20))
        assert options(m)==(max(a,b),9600)
        history=[]
        for j in range(20):
            rate=fraction(m,j)
            assert rate==check_fraction(m,j)
            law=uniform if j==0 else propose(cells,h,m,info,refresh=j)
            if j:
                expected=torch.from_numpy(reference(cells.numpy(),h.numpy(),m,info,refresh=j))
                torch.testing.assert_close(law,expected,rtol=1.e-12,atol=1.e-15)
            torch.testing.assert_close(law,uniform+2*rate*(high-uniform),rtol=1.e-12,atol=1.e-15)
            assert (law>=(1-rate)*uniform).all()
            if rate==0:
                assert torch.equal(law,uniform)
            tv=float((law-uniform).abs().sum()*.5)
            history.append(dict(first=j*1600+350 if j else 0,mix=rate,tv=tv,starts=10))
        assert history[1]['mix']==a and history[-1]['mix']==b
        report=record(m,[dict(history=history)]*2)
        assert abs(report['after_first']['mix']-(a+b)/2)<1.e-12
        assert abs(report['full']['mix']-(a+b)*19/40)<1.e-12
        copy=deepcopy(history)
        copy[5]['mix']+=.01
        reject(lambda:record(m,[dict(history=copy),dict(history=history)]))
    print('RESET_SCHEDULE_OK')


if __name__=='__main__':
    test()

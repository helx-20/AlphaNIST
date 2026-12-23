"""Hold within-task draws uniform and compare the task-only mixture to halftask."""
import numpy as np
import torch

from joint_reset import TASK_STRENGTH,reference
from online_starts import options,propose
from risk_bands import groups
from search_trial import Trial
from target_reset import probabilities
from test_online_starts import test as simulate


def test():
    torch.set_num_threads(1)
    assert TASK_STRENGTH=={'tasklight':.25,'taskheavy':.75}
    rng=torch.Generator().manual_seed(853)
    cells=torch.randint(35,(8192,),generator=rng)
    cells[-819:]=4
    task=cells%5
    p,_=probabilities(cells)
    probs=torch.randn(len(p),3,generator=rng).softmax(1)
    info=dict(groups=groups(cells,probs,'bandtotal'),probabilities=probs)
    n=torch.randint(3000,(len(cells),),generator=rng).double()
    steps=n*torch.randint(1,351,(len(p),),generator=rng)
    f=n*torch.rand(len(p),generator=rng).double()*(1+task)/5
    for h in (torch.stack((steps,n,f),1), torch.stack((steps,n,n*(task==4)),1),
              torch.zeros(len(p),3,dtype=torch.float64)):
        full=propose(cells,h,'bytask')
        half=propose(cells,h,'halftask',info)
        for m,alpha in TASK_STRENGTH.items():
            assert options(m)==(alpha,9600)
            assert Trial(m,66,1000).arm=='control'
            q=propose(cells,h,m)
            np.testing.assert_allclose(q.numpy(),reference(cells.numpy(),h.numpy(),m),
                                       atol=1.e-15,rtol=1.e-12)
            torch.testing.assert_close(q,p+2*alpha*(full-p),rtol=1.e-12,atol=1.e-15)
            assert (q>=(1-alpha)*p).all()
            torch.testing.assert_close(torch.bincount(task,q*(p/q)),torch.full((5,),.2,dtype=p.dtype),
                                       rtol=0.,atol=1.e-12)
            for j in range(5):
                v=q[task==j]
                assert v.min()==v.max()
                if m=='tasklight':
                    assert abs(float(v.sum()-half[task==j].sum()))<1.e-12
    for m in TASK_STRENGTH:
        simulate(method=m)
    print('TASK_STRENGTH_OK')


if __name__=='__main__':
    test()

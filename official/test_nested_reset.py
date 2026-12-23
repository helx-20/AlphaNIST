"""Check unequal catalogs, a cold start and highly concentrated failure histories."""
import numpy as np
import torch

from nested_reset import TASK_MIX,floor
from online_starts import options,propose
from risk_bands import groups,reference
from target_reset import probabilities


def run():
    torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(73)
    task=torch.arange(8192)%5
    task[-411:]=4
    cells=task+5*torch.randint(7,(len(task),),generator=rng)
    p,_=probabilities(cells)
    probs=torch.randn(len(cells),3,generator=rng).softmax(1)
    info=dict(probabilities=probs,groups=groups(cells,probs,'bandtotal'))
    visits=torch.randint(2000,(len(cells),),generator=rng).double()
    steps=visits*torch.randint(1,351,(len(cells),),generator=rng)
    failed=visits*torch.rand(len(cells),generator=rng).double()*(task+1)/5
    h=torch.stack([steps,visits,failed],1)
    assert set(TASK_MIX)=={'nested','halftask'}
    for history in (torch.zeros_like(h),h,torch.stack([steps,visits,visits*(task==4)],1)):
        base=propose(cells,history,'bandtotal',info)
        bytask=propose(cells,history,'bytask')
        full=propose(cells,history,'nested',info)
        for m in TASK_MIX:
            assert torch.equal(info['groups'],groups(cells,probs,m))
            q=propose(cells,history,m,info)
            np.testing.assert_allclose(q.numpy(),reference(cells.numpy(),history.numpy(),m,info),
                                       rtol=1.e-12,atol=1.e-15)
            assert options(m)==(1.-floor(m),9600)
            assert (p/q <= (4 if m=='nested' else 8/3)).all()
            desired=bytask if m=='nested' else .5*(p+bytask)
            for j in range(5):
                k=task==j
                torch.testing.assert_close(q[k].sum(),desired[k].sum(),rtol=0.,atol=1.e-12)
                torch.testing.assert_close(q[k]/q[k].sum(),5*base[k],rtol=1.e-12,atol=1.e-15)
            if m=='halftask':
                torch.testing.assert_close(q,(full+base)/2,rtol=1.e-12,atol=1.e-15)
        if not history.any():
            torch.testing.assert_close(full,p,rtol=1.e-12,atol=1.e-15)
        else:
            assert not torch.allclose(full,base) and not torch.allclose(full,bytask)
    print('NESTED_RESET_OK')


if __name__=='__main__':
    run()

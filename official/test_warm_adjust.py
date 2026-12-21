"""Cross-fold isolation, sign, and direct least-squares comparison."""
from types import SimpleNamespace

import torch

from warm_adjust import basis,solve,correct,assignment,KNOTS,RIDGE,SMOOTH,HORIZON


def test():
    x=basis()
    assert x.shape==(HORIZON,9)
    eye=torch.eye(len(KNOTS),dtype=x.dtype)
    assert torch.equal(x[list(KNOTS)],eye)
    assert torch.equal(x[96],(eye[1]+eye[2])/2)
    seed=torch.Generator().manual_seed(404)
    cells=torch.randint(0,35,(8192,),generator=seed)
    by=assignment(cells)
    assert torch.equal(by,assignment(cells))
    for j in range(5):
        counts=torch.bincount(by[cells%5==j])
        assert counts.max()-counts.min()<=1
    slot=torch.randint(8192,(1200,),generator=seed)
    length=torch.randint(1,HORIZON+1,(len(slot),),generator=seed)
    age=torch.arange(length.sum())-torch.repeat_interleave(length.cumsum(0)-length,length)
    labels=(torch.rand(len(slot),generator=seed)>.5).float()
    target=-torch.repeat_interleave(labels,length)
    d=SimpleNamespace(age=age,target=target,slot=slot,length=length,task=cells[slot]%5)
    values=torch.full_like(d.target,-.25)
    param,a,b=correct(values,d,cells)
    truth=torch.cat((values.double()-d.target.double(),torch.zeros(2*len(KNOTS)-1)))
    design=torch.cat((x[age],RIDGE**.5*eye,SMOOTH**.5*eye.diff(dim=0)))
    z=torch.linalg.lstsq(design,truth).solution
    torch.testing.assert_close(z,torch.tensor(param['heights'],dtype=torch.double),rtol=1e-9,atol=1e-10)
    torch.testing.assert_close(b,values-(x@z).float()[age])
    assert b.mean()<values.mean() and a.mean()<values.mean()
    sel=torch.repeat_interleave(by[slot]==3,length)
    d.target[sel]=0.
    p,c,e=correct(values,d,cells)
    assert p['folds'][3]==param['folds'][3]
    assert torch.equal(c[sel],a[sel]) and not torch.equal(c[~sel],a[~sel])
    assert not torch.equal(e[sel],b[sel])
    assert not solve(age,torch.zeros_like(values)).any()
    print('WARM_ADJUST_OK')


if __name__=='__main__':
    test()

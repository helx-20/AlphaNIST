"""Alternative within-task proposals from closed, delayed cohorts.

The cell is the task crossed with the start type. Its mean describes
the issued episodes, whose within-cell frequencies are adaptive.
"""
import numpy as np
import torch


# Use a cell prior, temper highly predictable failures, cost exponent.
PRIORS={'cellvar':(True,True,.5),'cell':(True,False,.5),
        'variance':(False,True,.5),'softcost':(True,False,.25)}
STRENGTH=32
# Independent of PRIORS, whose order defines the original four-arm study.
LONG_PRIORS={'weaklong':(False,False,8),'celllong':(True,True,32)}


def value(cells,h,method):
    if method in LONG_PRIORS:
        by_cell,variance,strength=LONG_PRIORS[method]
        exponent=.5
    else:
        by_cell,variance,exponent=PRIORS[method]
        strength=STRENGTH
    assert cells.ndim==1 and h.shape==(len(cells),3) and h.dtype==torch.float64
    assert ((cells>=0)&(cells<35)).all()
    cost,seen,bad=h.T
    assert ((bad>=0)&(seen>=bad)&(cost>=seen)&(cost<=350*seen+1e-6)).all()
    g=cells.long()
    t=g%5
    steps,total,failed=h.new_zeros((5,3)).index_add_(0,t,h)[t].T
    mean=(failed+1)/(total+100)
    length=(steps+640)/(total+10)
    if by_cell:
        steps,total,failed=h.new_zeros((35,3)).index_add_(0,g,h)[g].T
        mean=(failed+STRENGTH*mean)/(total+STRENGTH)
        length=(steps+STRENGTH*length)/(total+STRENGTH)
    rate=(bad+strength*mean)/(seen+strength)
    cost=(cost+strength*length)/(seen+strength)
    assert ((rate>0)&(rate<1)&(cost>0)).all()
    numerator=rate*(1.-rate) if variance else rate
    return numerator.sqrt()/cost.pow(exponent)


def reference(cells,h,method):
    """NumPy construction, including task totals and the uniform component."""
    assert method in (*PRIORS,*LONG_PRIORS,'history')
    strength=8 if method=='weaklong' else 32
    cell=np.asarray(cells,np.int64)
    c,n,f=np.asarray(h,np.float64).T
    assert c.shape==n.shape==f.shape==cell.shape
    assert ((cell>=0)&(cell<35)).all()
    q=np.zeros(len(cell))
    for t in range(5):
        mask=cell%5==t
        assert mask.any()
        v=n[mask].sum()
        p0=(f[mask].sum()+1)/(v+100)
        l0=(c[mask].sum()+640)/(v+10)
        if method in ('cellvar','cell','softcost','celllong'):
            group=cell[mask]//5
            def smooth(x,base):
                return ((np.bincount(group,x[mask],minlength=7)+32*base)/
                        (np.bincount(group,n[mask],minlength=7)+32))[group]
            p0=smooth(f,p0)
            l0=smooth(c,l0)
        prob=(f[mask]+strength*p0)/(n[mask]+strength)
        duration=(c[mask]+strength*l0)/(n[mask]+strength)
        score=np.sqrt(prob/duration)
        if method in ('cellvar','variance','celllong'):
            score*=np.sqrt(1-prob)
        if method=='softcost':
            score*=np.sqrt(np.sqrt(duration))
        q[mask]=.1/mask.sum()+.1*score/score.sum()
        assert (q[mask]>=.1/mask.sum()).all()
    np.testing.assert_allclose(np.bincount(cell%5,q),.2,atol=1.e-12,rtol=0.)
    return q

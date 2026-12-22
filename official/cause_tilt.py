"""Reweight failure causes only when forecasting which starts to draw."""
import numpy as np
import torch

from slot_prior import reference as history_law

# Relative score of safety through action five, subsequent safety, pure timeout.
TILTS={'hazards':(1.,1.,0.),'delays':(0.,0.,1.),
       'afterfive':(0.,1.,1.),'latehazard':(0.,1.,0.)}


def mass(length,result,method):
    """One contribution per completed episode, independent of its sampling weight."""
    assert length.shape==result.shape
    assert ((length>=1)&(length<=350)&(result>=1)&(result<=3)&
            ((result!=2)|(length==350))).all()
    early,late,timeout=TILTS[method]
    value=torch.zeros_like(length,dtype=torch.float64)
    value[result==2]=timeout
    value[(result==3)&(length<=5)]=early
    value[(result==3)&(length>5)]=late
    return value


def reference(cells,history,early,method):
    """Independent reconstruction from decayed totals, without the per-episode code."""
    cost,count,bad,safe=history.T
    assert early.shape==count.shape==cells.shape
    assert ((early>=0)&(early<=safe+1e-8)&(safe<=bad+1e-8)&(bad<=count+1e-8)).all()
    if method=='hazards':
        score=safe
    elif method=='delays':
        score=bad-safe
    elif method=='afterfive':
        score=bad-early
    elif method=='latehazard':
        score=safe-early
    else:
        raise ValueError(method)
    return history_law(cells,np.stack((cost,count,score),1),'history')

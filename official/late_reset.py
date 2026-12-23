"""Select reset states using safety failures after a specified action.

The boundary belongs to the early group. All transitions still contribute
their original rewards and importance-weighted loss to PPO.
"""
import numpy as np
import torch

from slot_prior import reference as history_law

# Cutoff in actions, risk mixture fraction and half-life in PPO updates.
LATE={'latelight':(5,.25,300),'lateheavy':(5,.75,300),
      'afterone':(1,.5,300),'aftersixteen':(16,.5,300),
      'laterecent':(5,.5,100),'latelong':(5,.5,900)}


def retained(length,result,method):
    assert length.shape==result.shape
    assert ((length>=1)&(length<=350)&(result>=1)&(result<=3)&
            ((result!=2)|(length==350))).all()
    return (result==3)&(length>LATE[method][0])


def cutoff(method):
    # Keep the independent ledger path explicit at the inclusive boundary.
    if method=='afterone':
        return 1
    if method=='aftersixteen':
        return 16
    assert method in ('latelight','lateheavy','laterecent','latelong')
    return 5


def reference(cells,h,early,method):
    """Rebuild probabilities from all unsafe terminations minus early ones."""
    cost,n,failed,safe=h.T
    assert early.shape==safe.shape==cells.shape
    assert ((early>=0)&(early<=safe+1e-8)&(safe<=failed+1e-8)&(failed<=n+1e-8)).all()
    late=np.maximum(safe-early,0.)
    q=history_law(cells,np.stack((cost,n,late),axis=1),'history')
    task=cells.astype(np.int64)%5
    p=.2/np.bincount(task)[task]
    alpha={'latelight':.25,'lateheavy':.75}.get(method,.5)
    out=p+2.*alpha*(q-p)
    np.testing.assert_allclose(np.bincount(task,out),.2,rtol=0.,atol=1e-12)
    assert (out>=(1.-alpha)*p-1e-15).all()
    return out

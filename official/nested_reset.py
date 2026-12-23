"""Change task frequency while preserving each bandtotal conditional reset law."""
import numpy as np
import torch

from joint_reset import propose as by_task
from target_reset import probabilities


# Coefficient on the risk-proportional task share. Within-task mix stays at 1/2.
TASK_MIX={'nested':.5,'halftask':.25}


def floor(method):
    return (1.-TASK_MIX[method])*.5


def propose(cells,h,method,score):
    p,band=probabilities(cells,score,mix=.5)
    # by_task assigns equal mass to each slot within its task. Dividing by p
    # therefore yields the same multiplier on every slot in that task.
    full=by_task(cells,h,'bytask')
    blend=2.*TASK_MIX[method]
    q=band*((1.-blend)+blend*(full/p))
    assert torch.isfinite(q).all() and (q>=floor(method)*p).all()
    assert abs(float(q.sum())-1.)<1.e-12
    task=cells.long()%5
    expected=(1.-blend)*p+blend*full
    torch.testing.assert_close(torch.bincount(task,q),torch.bincount(task,expected),rtol=0.,atol=1.e-12)
    return q


def reference(cells,h,method,band):
    """NumPy check from the raw history and a within-task reference."""
    task=np.asarray(cells,dtype=np.int64)%5
    rates=[]
    out=np.empty_like(band)
    for j in range(5):
        _,n,f=h[task==j].T
        prior=(f.sum()+1)/(n.sum()+100)
        rates.append(np.sqrt((f+32*prior)/(n+32)).mean())
    alpha={'nested':.5,'halftask':.25}[method]
    shares=(1-alpha)*.2+alpha*np.array(rates)/sum(rates)
    for j,mass in enumerate(shares):
        i=task==j
        assert abs(band[i].sum()-.2)<1.e-12
        out[i]=mass*band[i]/band[i].sum()
    assert abs(out.sum()-1)<1.e-12 and (out>0).all()
    return out

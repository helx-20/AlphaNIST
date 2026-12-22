"""Same-task replacement budgets, in the order of five.TASKS."""
import numpy as np
import torch


# Each entry is a divisor. Zero forbids replacement, including the best score.
CAPS={'exceptplug':(4,4,4,4,0), 'lowplug':(4,4,4,4,8),
      'onlyplug':(0,0,0,0,4), 'eighth':(8,8,8,8,8)}


class Room:
    def __init__(self,method,device):
        self.method=method
        div=torch.tensor(CAPS[method],dtype=torch.long,device=device)
        self.blocked=div==0
        self.denominator=div.clamp_min(1)

    def __call__(self,resets):
        assert resets.shape==(5,) and resets.dtype==torch.long
        return (resets//self.denominator).masked_fill(self.blocked,0)


def room_by_task(resets,divisor):
    """Offline replay on the final axis, including legacy scalar settings."""
    assert resets.ndim==2 and resets.shape[1]==5 and resets.dtype.kind in 'iu'
    if type(divisor) is int:
        assert divisor in (2,4)
        return resets//divisor
    assert tuple(divisor) in CAPS.values()
    out=np.zeros_like(resets)
    for j,d in enumerate(divisor):
        if d:
            out[:,j]=resets[:,j]//d
    return out

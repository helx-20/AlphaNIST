"""Persist a few real quartet moments after allocation without accessing the RNG."""
from pathlib import Path
import os
import torch

CUTS=(1,8,100,500,1000,1500,2000,2500,3000,3500,4000)


def record(drawer,step,q,counts,offset,summary):
    if step not in CUTS or 'NIST_TARGET_DIR' not in os.environ:
        return
    rank=drawer.seed-910000
    assert rank in (80,81)
    assert q.shape==(32768,4,4) and counts.shape==(32768,4) and offset.shape==(32768,1)
    assert q.dtype==summary.dtype==torch.float64 and counts.dtype==offset.dtype==torch.long
    name=Path(os.environ['NIST_TARGET_DIR'])/f'quartets-{rank}-{step}.pt'
    data=dict(seed=rank,step=step,gram=q.detach().cpu(),counts=counts.byte().cpu(),
              offset=offset.byte().cpu(),summary=summary.detach().cpu())
    with name.open('xb') as f:
        torch.save(data,f)
    print('CLEAN_QUARTETS',rank,step,flush=True)

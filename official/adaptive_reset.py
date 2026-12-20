"""Mix adaptive slot scores with a fixed task-conditional high-risk proposal."""
import torch


def high_risk(cells, scores):
    """Compute once per frozen bank. Split exact cutoff ties equally."""
    if cells.ndim!=1 or cells.shape!=scores.shape or not torch.isfinite(scores).all():
        raise ValueError('invalid slot scores')
    tasks=cells.long()%5
    high=torch.zeros_like(scores)
    for task in range(5):
        mask=tasks==task
        values=scores[mask]
        if not len(values):
            raise ValueError('missing task')
        k=max(1,round(.1*len(values)))
        edge=values.topk(k).values[-1]
        above=values>edge
        tied=values==edge
        high[mask]=(above.to(scores.dtype)+tied*((k-above.sum()).to(scores.dtype)/tied.sum()))/k
    return tasks,high


def mix(base,tasks,high):
    """Positive unnormalized scores after task balancing. Cache ratios at draw time."""
    torch._assert_async(((base>0)&torch.isfinite(base)).all(),"invalid base score")
    mass=base.new_zeros(5).scatter_add_(0,tasks,base)
    proposed=.5*base+.5*mass[tasks]*high
    return proposed,base/proposed


def record(previous,slots,reset_ids,ratio):
    """Update only new assignments, including when a slot is randomly drawn again."""
    previous[reset_ids]=ratio[slots[reset_ids]]

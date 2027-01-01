"""Add one prefix-balanced replay after seven unchanged choices. Share the global quota draw."""
import torch
import global_order as prior
from prefix_order import bank,layout

BASE=prior.expand
ARMS=prior.ARMS+('prefix',)


def expand(gram,w,shuffle,seed):
    book,frozen=BASE(gram,w,shuffle,seed)
    picks,weights=book['global']
    n=torch.zeros_like(w,dtype=torch.long)
    n.scatter_add_(0,picks.flatten(),torch.ones_like(picks.flatten()))
    def stream(k):
        return torch.Generator(device=w.device).manual_seed(seed+k)
    rank=torch.randperm(len(w),device=w.device,generator=stream(1))
    offset=torch.randint(20,(),device=w.device,generator=stream(2))
    ids=layout(n,rank,offset,4)
    book['prefix']=(ids,weights)
    assert tuple(book)==ARMS
    return book,frozen


def activate():
    import clean_shadow
    assert prior.expand is BASE
    prior.activate()
    prior.expand=expand
    clean_shadow.ARMS=ARMS
    print('SHADOW_PREFIX',ARMS,flush=True)

"""Seventh replay on the same pool. The six original draws use their unchanged streams."""
import torch
from global_quota import layout, quota, weights, check_optimal
from clean_schedule import ARMS as SIX,arrange,measure

ARMS=SIX+('global',)


def global_draw(gram,groups,w,order,shift,d):
    energy=torch.empty_like(w)
    energy[groups]=gram.diagonal(dim1=1,dim2=2).clamp_min(0.)
    c=quota(energy,d)
    check_optimal(energy,c)
    ids=layout(c,order,shift,d)
    wt,err=weights(w,c,d)
    return ids,wt.float(),c,energy,err


def expand(gram,w,shuffle,seed):
    book,frozen=arrange(gram,w,shuffle,seed+4)
    dev=w.device
    # Slots +1 and +2 were reserved but unused. Draw independently of the grouping.
    def generator(k):
        return torch.Generator(device=dev).manual_seed(seed+k)
    rank=torch.randperm(len(w),device=dev,generator=generator(1))
    offset=torch.randint(20,(),generator=generator(2),device=dev)
    picks,wt,*_=global_draw(gram,shuffle.reshape(4,-1).T,w,rank,offset,4)
    book['global']=(picks,wt)
    assert tuple(book)==ARMS
    return book,frozen


@torch.no_grad()
def from_rollout(alg,mass,seed):
    assert mass.shape==(32,4096) and mass.is_floating_point() and 0<seed<2**32
    shuffle=torch.randperm(mass.numel(),device=mass.device,
                           generator=torch.Generator(device=mass.device).manual_seed(seed))
    w=mass.flatten().double()
    g=shuffle.reshape(4,-1).T.contiguous()
    gram=measure(alg.actor,alg.storage,g,w,alg.entropy_coef)
    return expand(gram,w,shuffle,seed)


def activate():
    import clean_shadow
    assert clean_shadow.ARMS==SIX
    clean_shadow.ARMS=ARMS
    clean_shadow.from_rollout=from_rollout
    print('SHADOW_PLUS',ARMS,flush=True)

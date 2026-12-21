from types import SimpleNamespace
import torch
from uniform_fork import UniformStarts


def test():
    cells=torch.tensor([0,5,1,2,7,12,3,4,9])
    n=1024
    recorded=torch.full((n,),-1)
    def reset(*,env_ids,state_ids):
        assert state_ids.shape==(n,)
        recorded[env_ids]=state_ids[env_ids]
        return recorded
    acc=SimpleNamespace(_sampler=SimpleNamespace(reset=reset))
    torch.manual_seed(88)
    state=torch.get_rng_state()
    gen=UniformStarts(cells,n,752)
    original=gen.attach(acc)
    acc._sampler.reset(env_ids=torch.arange(0,n,2))
    assert (recorded[::2]>=0).all() and (recorded[1::2]==-1).all()
    first=recorded.clone()
    acc._sampler.reset(env_ids=torch.arange(1,n,2))
    assert torch.equal(first[::2],recorded[::2]) and (recorded[1::2]>=0).all()
    assert torch.equal(UniformStarts(cells,n,752).draw()[::2],recorded[::2])
    acc._sampler.reset=original
    assert acc._sampler.reset is reset
    assert torch.equal(gen.counts,torch.bincount(recorded))
    draws=torch.cat([gen.draw() for _ in range(300)])
    assert torch.equal(state,torch.get_rng_state())
    freq=torch.bincount(draws)/len(draws)
    ref=.2/torch.bincount(cells%5)[cells%5]
    assert (freq-ref).abs().max()<.003


if __name__=='__main__':
    test()
    print('PASS')

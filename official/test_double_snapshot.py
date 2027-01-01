"""Check that the two-pool snapshot isolates every leaf from later storage writes."""
import torch
from types import SimpleNamespace
from tensordict import TensorDict

import clean_double_hook as h


def run():
    n=h.N
    obs=TensorDict({'actor':torch.arange(n*3).reshape(32,-1,3).float(),
                    'critic':torch.arange(n*2).reshape(32,-1,2).double()},batch_size=[32,n//32])
    def tensor(i):
        return torch.full((32,n//32,2),float(i))
    st=SimpleNamespace(observations=obs,actions=tensor(3),values=tensor(4),advantages=tensor(5),
                       returns=tensor(6),actions_log_prob=tensor(7),distribution_params=(tensor(8),tensor(9)))
    a=h.view(st,True)
    b=h.view(st,False)
    sig=h.key(a)
    assert h.key(b)==sig
    assert a['observations'].batch_size==torch.Size([n])
    for k,x in b.items():
        if k=='observations':
            for y in x.values():
                y.add_(1.)
        else:
            x.add_(2.)
    assert h.key(b)!=sig and h.key(a)==sig
    h.HOLD.update(a=a,b=b)
    try:
        row=torch.arange(n//8)
        ids=torch.cat((row,row+n)).repeat(20,1)
        run=h.batches(SimpleNamespace(Batch=SimpleNamespace),ids,torch.ones(2*n))
        batch=next(run(4,5))
        for field in ('actor','critic'):
            left,right=batch.observations[field].chunk(2)
            assert torch.equal(left,a['observations'][field][row]) and torch.equal(left+1,right)
        assert (batch.actions[:n//8]==3).all() and (batch.actions[n//8:]==5).all()
        assert h.key(a)==sig
    finally:
        h.HOLD.clear()


if __name__=='__main__':
    run()
    print('OK snapshot clone, storage mutation and mixed batch')

"""Large shared CDF, explicit reset order, and variable-size reset batches."""
from types import SimpleNamespace as NS

import numpy as np
import torch

from pool_catalog import COUNTS,SIZE,WIDTH
from pool_draw import PoolStarts


def run():
    torch.set_num_threads(1)
    cells=torch.arange(5).repeat_interleave(torch.tensor(COUNTS))
    cells=cells[torch.randperm(SIZE,generator=torch.Generator().manual_seed(48))]
    risk=torch.linspace(0.,1.,SIZE,dtype=torch.float64)
    sampler=NS(_group_size=SIZE,_scores=('unused',),indices=NS(torch=torch.full((WIDTH,),-1,dtype=torch.int32)),
               state_ids=NS(torch=torch.full((WIDTH,),-1,dtype=torch.long)),
               invalid_requests=NS(torch=torch.zeros(WIDTH,dtype=torch.bool)))
    def assign(*,env_ids,state_ids):
        sampler.indices.torch[env_ids]=state_ids[env_ids].int()
        sampler.state_ids.torch[env_ids]=state_ids[env_ids]
        return sampler.state_ids
    sampler.reset=assign
    acc=NS(sampled_slots=torch.full((WIDTH,),-1,dtype=torch.long),_sampler=sampler,
           episode_ratio=torch.ones(WIDTH))
    before=torch.random.get_rng_state()
    draw=PoolStarts(cells,760066,risk)
    draw.install(acc)
    truth=[]
    for i in range(70):
        lanes=torch.arange(WIDTH) if i==0 else torch.arange(i,WIDTH,2).flip(0)
        draw.tick=i
        sampler.reset(env_ids=lanes)
        truth.append(WIDTH*i+lanes)
    assert (acc.episode_ratio==1).all() and torch.equal(before,torch.random.get_rng_state())
    d=draw.audit()
    index,slot=d['resets'].T
    assert torch.equal(index,torch.cat(truth))
    expected=.5/SIZE+.5*risk.numpy()/risk.numpy().sum()
    np.testing.assert_array_equal(slot.numpy(),np.searchsorted(expected.cumsum(),d['uniforms'].numpy(),side='right'))
    assert int(slot.max())>=SIZE-100 and int(slot.max())>65535
    assert d['draws']==torch.bincount(cells[slot.long()]).tolist()
    twin=PoolStarts(cells,760066,risk)
    assert torch.equal(torch.cat([twin.draw(WIDTH) for _ in range(40)])[:len(slot)],slot)
    assert torch.equal(before,torch.random.get_rng_state())
    assert abs(sum(d['q'])-1)<1.e-10 and .0<d['min_w']<1<d['max_w']<2.097
    print('OK',d['total'],'resets, exact independent CDF and batching check')


if __name__=='__main__':
    run()

"""Strata split slots, include singleton draws, and never affect action RNG state."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from online_starts import OnlineStarts
from reset_strata import STRATA, SHUFFLE, reconstruct
from target_reset import TestStarts, probabilities
from test_online_starts import reject, test
from test_online_transition import run


def boundaries(method):
    gen=torch.Generator().manual_seed(670)
    cells=torch.randperm(113,generator=gen)%35
    proposal=OnlineStarts(cells,560109,method)
    baseline=TestStarts(cells,560109)
    expected=torch.Generator().manual_seed(560109+SHUFFLE)
    jitter=torch.Generator().manual_seed(560109)
    policy=torch.get_rng_state().clone()
    u=torch.cat([torch.rand(65536,generator=jitter,dtype=torch.float64) for _ in range(2)])
    assert torch.equal(proposal.draw(4096),baseline.draw(4096))
    assert not proposal.strata.ranks
    p=proposal.p
    offset=4096
    for tick,n in ((1,1),(2,3),(1949,61435),(1950,512),(1951,1),(3550,100)):
        if tick in (1950,3550):
            score=torch.ones(len(cells))
            score[tick%2+tick//100]=1.e6
            q=probabilities(cells,score)[1] if method=='stratarisk' else p
            proposal._set_law(tick,q)
        proposal.ticks=tick-1
        if tick==1950:
            assert len(proposal.buffer)==1
        if tick==1949:
            assert proposal.draw(0).numel()==0
        actual=proposal.draw(n)
        ranks=torch.randperm(n,generator=expected)
        assert torch.equal(proposal.strata.ranks[-1],ranks)
        key=cells.numpy()//5 if method=='strata' else (proposal.q/p).numpy()
        index=np.lexsort((np.arange(len(key)),key,cells.numpy()%5))
        cdf=proposal.q.numpy()[index].cumsum()
        values=(u[offset:offset+n].numpy()+ranks.numpy())/n
        assert np.array_equal(actual.numpy(),index[np.searchsorted(cdf,values,side='right')])
        if tick==1950 and method=='stratarisk':
            # One high-mass slot overlaps many strata, so repeats are required.
            assert int((actual==tick//100).sum())>=50
        offset+=n
    assert torch.equal(policy,torch.get_rng_state())


def corrupt():
    u=np.array([.1,.2,.3,.4,.8,.7,.9,.1],float)
    starts=np.array([0,0,0,2,2,2,6,6])
    k=dict(seed=32,shuffle=32+SHUFFLE,ranks=torch.tensor([2,1,0,0,1],dtype=torch.int32))
    def restore(**kw):
        return reconstruct('strata',dict(k,**kw),starts,3,u)
    np.testing.assert_allclose(restore(),[.1,.2,.3,.8,.6,.7/3,.45,.55])
    reject(lambda:restore(shuffle=0))
    for ranks in ([2,1,1,0,1],[2,1,0,0,2],[-1,1,0,1,0],[2,1,0,0]):
        reject(lambda:restore(ranks=torch.tensor(ranks,dtype=torch.int32)))


if __name__=='__main__':
    torch.set_num_threads(1)
    corrupt()
    for m in STRATA:
        boundaries(m)
        test(method=m)
        with TemporaryDirectory() as folder:
            run(Path(folder),m)
    print('RESET_STRATA_OK')

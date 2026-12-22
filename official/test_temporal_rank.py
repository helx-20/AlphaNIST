"""Match the independent replay and detect changes at either end of the ranking."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch

from continuation_pairs import rankings
from light_split import plan
from temporal_rank import AHEAD, TIMED, TemporalRank, combine, metadata, parameters, validate


def rejects(fn):
    try:
        fn()
    except (AssertionError,ValueError):
        return
    raise AssertionError('malformed record accepted')


def run(model=None):
    rng = torch.Generator().manual_seed(4)
    n = 4096
    x = torch.rand((n,294),generator=rng)
    c,h = torch.rand((2,n),generator=rng)
    c[:4]=torch.tensor([0.,1.,1.e-8,1.e-6])
    h[:4]=1-c[:4]
    task=torch.arange(n)%5
    unit=torch.ones(n)
    curves=parameters()
    for method,label in TIMED.items():
        if model is not None:
            before=torch.get_rng_state().clone()
            ranker=TemporalRank(method,model,'cpu')
            assert torch.equal(before,torch.get_rng_state())
            with torch.inference_mode():
                rank=ranker.score(x,c)
                h=ranker.net(x).softmax(1)[:,1]
        else:
            rank=combine(method,c,h,curves)
        check=rankings(np.stack([c.numpy(),h.numpy()],1),curves)[label]
        np.testing.assert_allclose(rank.numpy(),check,atol=1.e-15,rtol=1.e-12)
        p=plan(task,unit.long(),unit,rank,rng,quota=100)
        expected=torch.stack((c,h,rank.float()),1)
        low=torch.cat((p.dst[:,None],p.keep),1)
        data=dict(**metadata(method),high=expected[p.src],low=expected[low])
        if model is not None:
            ranker.record(p)
            measured=ranker.data()
            for k in ('high','low'):
                assert torch.equal(data[k],measured[k])
        rows=np.zeros((len(p.src),8),np.float32)
        rows[:,7]=(p.fan-1).numpy()
        rows[:,6]=rank[p.src].numpy()
        result=validate(method,rows,data)
        assert result['high']['frames']==len(p.src) and result['low']['frames']==4*len(p.dst)
        assert result['model']==AHEAD
        for field in ('high','low'):
            for j in range(3):
                corrupt=deepcopy(data)
                corrupt[field].reshape(-1,3)[0,j]=float('nan')
                rejects(lambda:validate(method,rows,corrupt))
                corrupt=deepcopy(data)
                corrupt[field].reshape(-1,3)[0,j]=.791
                rejects(lambda:validate(method,rows,corrupt))
        rejects(lambda:validate(method,rows,dict(data,model='0'*64)))
        rejects(lambda:validate(method,rows,dict(data,low=data['low'][:-1])))
    rejects(lambda:combine('mean',c,h,curves))


if __name__=='__main__':
    torch.set_num_threads(1)
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
    print('TEMPORAL_RANK_OK')

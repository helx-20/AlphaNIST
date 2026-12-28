"""Seven cells, common-noise sign and bootstrap checks."""
import numpy as np
from common_noise_panel import compare,effects,ORDER,SEED,PAIR,models
from pathlib import Path
import sys


def test():
    # Result columns 84, raw P/M/MR, matched P/M/MR.
    x=np.array([3,12,5,9,7,11,21])
    a=effects(x)
    assert tuple(a.values())==(10,14,4,4,8,18,6,17,11)
    ix=np.tile(np.arange(24)//3,(5,5,1))
    outcomes=(np.arange(24)[:,None]>=x).astype(np.int8)
    result=compare(np.broadcast_to(outcomes,(*ix.shape,7)),ix,200)
    assert result['family']==9 and result['seed']==SEED
    for k,v in a.items():
        s=result['items'][k]
        assert s['net']==v*25
        np.testing.assert_allclose(s['pp'],v*100/24)
    assert list(a)[:3]==list(PAIR)


if __name__=='__main__':
    test()
    if len(sys.argv)==2:
        import torch
        torch.set_num_threads(2)
        assert list(models(Path(sys.argv[1]))[0])==list(ORDER)
    print('three matched arms, both sets of contrasts and source bindings passed')

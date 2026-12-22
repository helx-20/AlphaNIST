"""Test delayed updates, composite coefficients, and the full CPU rollout hooks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import torch

from blend_starts import BLENDS,BlendStarts,bound,votes
from score_split import rule
from search_trial import Trial


def reject(fn):
    try:
        fn()
    except (ValueError,AssertionError,RuntimeError):
        return
    raise AssertionError('invalid blend accepted')


@torch.inference_mode()
def nested():
    n=32
    # One leaf lasts 2 actions, three cousins last 4, 6 and 8.
    # The root starts just before a law change and ends after it.
    tick=1948
    r=tick*n+7
    rows=torch.tensor([[(tick+k-1)*n+j,r,3,d,1,j in (0,1),j in (0,1)]
                       for j,(k,d) in enumerate([(2,2),(4,6),(6,6),(8,6)])])
    b=votes(rows,n,1600,10)
    torch.testing.assert_close(b[3],torch.tensor([4.,1.,2/3],dtype=torch.float64))
    assert torch.count_nonzero(b)==3
    reject(lambda:votes(rows[:-1],n,1600,10))
    reject(lambda:votes(torch.cat((rows,rows[-1:])),n,1600,10))
    cells=torch.arange(100)%35
    for method,cap in zip(BLENDS,(16/9,8/3,8/3,4.),strict=True):
        divisor,mix=BLENDS[method]
        assert rule(method)==(divisor,True)
        assert abs(bound(method)-cap)<1.e-12
        for seed,nupd in ((66,1000),(966,128),(94,1000),(96,1000)):
            t=Trial(method,seed,nupd)
            assert t.arm=='tree' and t.entropy==0.
        reject(lambda:Trial(method,966,36))
        z=BlendStarts(cells,1234,method)
        z.ticks=1956
        z.first.append(1950)
        z.previous=torch.full_like(z.ratio,.25)
        z.ratio.fill_(1.2)
        slots=torch.full((4,),3)
        relative=z.origin(slots,torch.full((4,),z.ticks-tick))
        case=relative*(4/3)/torch.tensor([2,6,6,6])
        assert abs(float(case.sum())-1/3)<1.e-7
        assert float(z.origin(slots,torch.full((4,),6)).min())>1
        # A rare initial slot can legitimately have less than 1/32 final weight.
        assert float(relative[0])/32<1/32
    print('NESTED_BLEND_OK')


def replay():
    from test_score_transition import run
    torch.set_num_threads(1)
    for method in BLENDS:
        torch.manual_seed(49)
        with TemporaryDirectory() as tmp:
            run(Path(tmp),method)


if __name__=='__main__':
    nested()
    if '--full' in sys.argv:
        replay()

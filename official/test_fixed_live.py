"""CPU-only test with both private probability arrays and the archived 72k collector."""
from pathlib import Path
import os
import sys

import numpy as np
import torch

from fixed_draw import PINS,score_table,observe_refit
from fixed_integrity import cache


def run(root,work):
    import pool_catalog,pool_draw,flow_draw,more_plan
    from pool_runtime import BANK
    from grow_source import parent_risk
    from target_training import fingerprint
    cells=pool_catalog.check(root,BANK)['cells']
    risk=parent_risk(root,more_plan.NAME,more_plan.REFERENCE)['scores']
    # No job is constructed. The archived snapshot is imported in this process only.
    assert not hasattr(pool_catalog,'prior_score_table')
    pool_catalog.prior_score_table=pool_catalog.score_table
    pool_draw.score_table=flow_draw.score_table=score_table
    for name,pins in PINS.items():
        os.environ['NIST_FIXED_TABLE']=str(work/f'fixed72-{name}.npy')
        more_plan.FIXED=pins
        ref=flow_draw.Evolving(cells,760074,risk)
        other=flow_draw.Evolving(cells,760074,risk.flip(0))
        paths=[]; order=[]; times=[512,1152]
        for i,t in enumerate(times):
            for n in [4096,91,0,53]*23:
                paths.append(ref.draw(n))
                assert torch.equal(other.draw(n),paths[-1])
            ref.tick=t
            tv,h,left=observe_refit(ref,t,risk.roll(i+1))
            order.append(dict(rank=0,tick=t,offset=ref.total,cached=left,sha=h))
            assert tv==0. and torch.equal(other.buffer,ref.buffer)
            slots=paths[-1][:3]
            roots=torch.tensor([0,513*4096,1153*4096])
            assert torch.equal(ref.mass(slots,roots),other.mass(slots,roots))
        q=ref.q.numpy()
        tape=torch.cat(ref.tape)
        summary=dict(total=ref.total,uniforms=tape[:ref.total],remaining_uniforms=ref.buffer,
                     versions=torch.stack(ref.tables),after=ref.at,reset_offset=ref.order)
        assert cache(summary,0,order,q)==fingerprint([tape])
        cdf=q.cumsum()
        cdf[-1]=1.
        draws=np.searchsorted(cdf,summary['uniforms'].numpy(),side='right')
        np.testing.assert_array_equal(draws,torch.cat(paths).numpy())
        print(name,ref.total,fingerprint([ref.p,ref.q]),fingerprint([ref.ratio]),order[-1]['cached'])


if __name__=='__main__':
    torch.set_num_threads(4)
    run(*map(Path,sys.argv[1:]))

"""Common motion, pure direction, off-axis movement, zero targets, heterogeneous scales and clipping."""
from copy import deepcopy
import numpy as np
import torch
from aim_match import stats,check,collect
from aim_motion import aligned
from focus_motion import measure


def test():
    torch.set_num_threads(2)
    torch.manual_seed(88)
    task=torch.arange(5).repeat_interleave(120)
    x=torch.randn((len(task),8),dtype=torch.double)
    s=.2+.6*torch.rand(8,dtype=torch.double)
    u=torch.zeros_like(x)
    u[:,0]=.2
    u[0]=0.
    extra=torch.zeros_like(x)
    extra[:,1]=1.
    offsets=dict(aimstep=u+extra,aimzero=extra,raystep=u+extra,rayzero=0.*extra,
                 meanredo=-2.*u,baseredo=.5*u)
    inputs=(x,s)
    outs={k:(x+d*s,s*(1.+.1*i)) for i,(k,d) in enumerate(offsets.items())}
    rows={k:dict(axis=aligned(x,z[0],s,u,task),metrics=measure(inputs,z,u,task)) for k,z in outs.items()}
    pairs=collect(inputs,outs,u,task,rows)['pairs']
    m=pairs['JI'][0]['all8']
    np.testing.assert_allclose([m['coefficient'],m['actual_error2'],m['delta_error2']],[1,1,0],atol=1.e-13)
    assert pairs['JI'][0]['executed7']['delta_error2']>0
    m=pairs['LK'][0]
    np.testing.assert_allclose([m['axis8']['delta_error2'],m['all8']['delta_error2']],[0,1],atol=1.e-13)
    m=pairs['GE'][0]['all8']
    assert np.isclose(m['coefficient'],-2.5) and m['same']==0
    for k in pairs['JI'][0]['all8']:
        broken=deepcopy(pairs)
        broken['JI'][1]['all8'][k]+=.1
        try:
            check(broken,rows)
        except AssertionError:
            continue
        raise AssertionError(k)
    import contextlib,io
    from aim_match_note import render,AGES
    s=io.StringIO()
    with contextlib.redirect_stdout(s):
        render({i:pairs for i in AGES})
    for i in AGES:
        assert s.getvalue().count(f'](aimMotion{i}.json)')==9
    print('PASS 3 paired shifts on 18 task rows, zero axis, clipping, 11 corruptions')


if __name__=='__main__':
    test()

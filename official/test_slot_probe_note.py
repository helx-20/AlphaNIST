"""Synthetic display, sign, endpoint, shape, and integrity checks."""
from contextlib import redirect_stdout
from io import StringIO
from copy import deepcopy
import numpy as np
from slot_probe_note import validate,interpretation,show
from slot_probe_stats import ORDER,RESULTS,PRIMARY,BRIDGE,PRIOR,curves,seven,intervals
from test_slot_probe_stats import must_fail


def fixture():
    rng=np.random.default_rng(8791)
    z=np.zeros((3,5,64),dtype=np.int64)
    z[1:]=rng.integers(8,72,size=(2,5,64))
    z[0]=20480-z[1:].sum(0)
    p=z[0]*100./20480
    lines=curves(p)
    x=seven(lines)
    y=seven(curves(p+rng.normal(0,.06,(500,5,64))))
    overview={k:dict(series=v.tolist(),first7=float(x[k]),mean=float(v.mean())) for k,v in lines.items()}
    return dict(seed=7341,draws=5000,strata=25,order=ORDER,outcomes=RESULTS,
                counts=z.tolist(),overview=overview,prior=intervals(x,y,PRIOR),
                primary=intervals(x,y,PRIMARY),bridge=intervals(x,y,BRIDGE))


def test():
    a=fixture()
    z=validate(a)
    with redirect_stdout(StringIO()) as buf:
        show(a,z.reshape(3,5,2,2,2,8))
        msg=buf.getvalue()
    assert msg.count('八点平均 |')==2 and interpretation(a) in msg
    checks=[
        (['strata'],5),
        (['counts',0,0,2],20480),
        (['overview','fixed_overall_interaction','series',7],-9.),
        (['overview','fixed_rj45_scaled','mean'],-9.),
        (['overview','change_overall','first7'],1.2),
        (['bridge','critical'],0.),
        (['prior','items',PRIOR[0],'se'],6.),
        (['bridge','items',BRIDGE[0],'pp'],6.),
        (['primary','items',PRIMARY[1],'joint',1],-8.),
        (['primary','items',PRIMARY[3],'direction'],'missing')]
    for steps,value in checks:
        d=deepcopy(a)
        row=d
        for k in steps[:-1]:
            row=row[k]
        row[steps[-1]]=value
        must_fail(lambda:validate(d))
    print('shape, windows, directions, renderer and',len(checks),'rejections passed')


if __name__=='__main__':
    test()

"""Missing arms stay absent. Partial tables never fill the preregistered comparisons."""
import numpy as np
from aim_partial import changes,effects,SPAN,ref

assert sum(map(len,SPAN.values()))==51
for method in SPAN:
    for a in range(73,81):
        try:
            _,name=ref(method,a)
        except AssertionError:
            assert a not in SPAN[method]
        else:
            assert a in SPAN[method] and name.endswith(str(a))
rng=np.random.default_rng(2578)
x=rng.integers(0,3,size=(5,5,4096),dtype=np.int8)
y=rng.integers(0,3,size=x.shape,dtype=np.int8)
z=changes(y,x)
assert z['recovered']==int(((y==0)&(x!=0)).sum())
assert z['lost']==int(((x==0)&(y!=0)).sum())
assert z['success_safety_timeout'][0]==z['recovered']-z['lost']
assert changes(x,x)['success_safety_timeout']==[0,0,0]
for r in rng.integers(100000,102401,size=(101,4)):
    pp,pj,jp,jj=r
    d=effects(dict(pp=pp,pj=pj,jp=jp,jj=jj))
    assert d['total']==jj-pp==d['average_scale']+d['average_model']
    assert d['interaction']==(jj-jp)-(pj-pp)
print('AIM_PARTIAL_OK')

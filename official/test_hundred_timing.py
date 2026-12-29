import numpy as np
from hundred_timing import hist,detail,kinds

y=np.zeros((5,5,4096),dtype=int)
t=np.ones_like(y)
y[0,0,:5]=[1,2,2,3,4]
t[0,0,:5]=[8,9,32,33,375]
assert kinds(y).sum((0,1,2)).tolist()==[3,1,1,5]
z=hist(y,t)
s=hist(y*0,t*0+1)
a,b=detail(z,s),detail(s,z)
assert a['early']['all']==[0,0,3] and a['late']['all']==[0,0,1]
for k in ('early','late','last25'):
    np.testing.assert_allclose(a[k]['all'],-np.array(b[k]['all']))
for i in (0,1,2,3,4):
    wrong=t.copy()
    wrong[0,0,i]=[9,8,33,32,374][i]
    try:
        hist(y,wrong)
    except AssertionError:
        pass
    else:
        raise AssertionError(i)
print('ok')

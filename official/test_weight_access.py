"""A stratified Jensen envelope can shrink under refinement, including to zero."""
import numpy as np
from weight_access import sums,base

w=np.array([1.,2.,1.,2.])
y=np.array([True,False,False,True])
t=np.array([1,4,3,2])
a,b,c=[sums(w,y,t,g) for g in (np.zeros(4,int),np.arange(4)//2,np.arange(4))]
assert a['gain']==1.25 and b['gain']==.8 and c['gain']==0
assert a['mixed']==1 and b['mixed']==2 and not c['mixed']
assert abs(base(w,y,t)['rate']-(5.-9./4)/10)<1.e-14
from weight_access import forward
m=np.array([[1,0,8,0,0,0,2,0,100],
            [1,0,8,0,0,1,2,1,63650],
            [1,0,8,0,1,0,2,0,63651],
            [1,0,8,0,2,0,2,0,64000],
            [1,0,9,0,2,1,2,1,64008],
            [2,1,8,0,2,1,2,1,64016]],float)
f=forward(m,.1)
assert f['train']==2 and f['test']==3 and f['levels']==[1,1,1]
assert f['estimate']==.75 and f['cost']==6
print('partition cost, refinement and reference rate OK')

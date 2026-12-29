import numpy as np
from hundred_exchange import analyze,triple

p,m,r=np.meshgrid(np.arange(5),np.arange(5),np.arange(5),indexing='ij')
a=triple(p,m,r)
s=analyze(a)
assert a.sum()==125 and a[:,1,1,1].sum()==8
assert (np.array(s['P_M']['change'])==0).all()
assert s['P_M']['table'][1][2]==10
p=np.array([[[1,2,3,4,0,0]]]*5).transpose(1,0,2)
m=np.array([[[3,3,1,3,3,3]]]*5).transpose(1,0,2)
v=analyze(triple(p,m,p))
assert v['P_M']['change']==[-10,-5,20,-5]
assert v['M_MR']['change']==[10,5,-20,5]
assert v['P_M']['table'][1][2]==10 and v['P_M']['table'][2][1]==5
print('ok')

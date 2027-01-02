import numpy as np
from ratio_slope_stats import components,calculate,B,SEED
rng=np.random.default_rng(144)
x=rng.normal(size=(48,3,20,12))
x[...,0]=x[:,0,0,0,None,None]
x[...,6]=x[...,3:6].sum(-1)
x[...,7:9]=rng.random((48,3,20,2))*.35
x[...,9]=abs(x[...,3])+1.
x[...,10:]=rng.random((48,3,20,2))*1e-6
x[:,:,0]=x[:,0,0,None]
z=calculate(x)
def split(a):
    p,b,c,d,e,f,g=a[:7]
    return np.array([b-p+d-c,c-p+d-b,2*e,2*f,2*(g-d),2*g])/2
w=np.array([[sum(split(r) for r in a[1:])/19-split(a[0]) for a in q] for q in x])
t=w.mean(0)
r=np.random.default_rng(SEED).integers(48,size=(B,48))
v=np.stack([w[ii].mean(0) for ii in r])
se=v.std(0,ddof=1)
c=np.quantile((abs(v-t)/se).reshape(B,-1).max(1),.95)
np.testing.assert_allclose(z['table'],np.stack((t,se,t-c*se,t+c*se),axis=2),rtol=1.e-12,atol=1.e-13)
for i in range(12):
    y=x.copy()
    y[3,1,0,i]+=1.e-2
    try:calculate(y)
    except AssertionError:pass
    else:raise AssertionError(i)
print('SLOPE_STATS_OK',c)

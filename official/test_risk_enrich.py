"""Enumeration of history splits, task shift, and conditional sampling effects."""
import numpy as np
from risk_enrich import analyze,history_bins,probability,TASKS

t=np.repeat(np.arange(5),6)
n=len(t)
x=np.zeros((n,8),dtype=np.int64)
x[:,1]=10
x[:,2]=x[:,3]=np.tile([1,1,2,2,0,0],5)
x[:,4]=np.tile([1,1,0,0,0,0],5)
z=np.zeros_like(x)
z[:,1]=10
z[:,2]=z[:,3]=z[:,4]=np.arange(n)%2+t+1
assert not history_bins(x)['seen'][4] and history_bins(x+z)['seen'][4]
for risk,mode in [(.1+.0*t,0),(.1+.1*t,1),(.1+.2*(np.arange(n)%2),2)]:
    p,q=probability(t,risk,np.ones_like(t))
    data=analyze(t,x,p,q,z)
    for group,m in history_bins(x).items():
        d=data[group]
        for key,w in [('p',p),('q',q)]:
            direct=sum(w[i]*z[i,4]/z[i,1] for i in range(n) if m[i])*10000
            np.testing.assert_allclose(d[key]['events'][0],direct)
        if mode==0:
            np.testing.assert_allclose([d[k] for k in ('multiple','mass_ratio','within','within_task')],1.)
        if mode==1:
            assert d['within']>1
            np.testing.assert_allclose(d['within_task'],1.)
        if mode==2:
            assert d['within_task']>1
            np.testing.assert_allclose(d['within'],d['within_task'])
            np.testing.assert_allclose(d['mass_ratio'],1.)
print('OK: equal weights, pure task shift and within-task lift')

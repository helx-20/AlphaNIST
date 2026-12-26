import numpy as np
from action_scale import fit,risk,effect,analyze

rng=np.random.default_rng(7834)
x=rng.normal(size=(96,2,4,20))
y=rng.normal(size=x.shape)*.2+x*np.array([.3,.4])[None,:,None,None]
def make(x,y):
    return np.stack((x*0+1,x*y,x*x,y*y),3).sum(-1)

d=np.zeros((96,2,4,3,11))
d[:,:,:,0,:4]=make(x,y)
d[:,:,:,1:,:4]=5
r=analyze(d)
c=np.array(r['coef'])
np.testing.assert_allclose(c,(x[:48]*y[:48]).sum((0,2,3))/(x[:48]**2).sum((0,2,3)))
for a,z in zip((np.zeros(2),np.ones(2),c),r['mse'],strict=True):
    np.testing.assert_allclose(z,((a[None,:,None,None]*x[48:]-y[48:])**2).mean((0,2,3)))
for j,p in enumerate(('AB','AC')):
    for k,n in enumerate(('scaled_minus_zero','scaled_minus_raw')):
        np.testing.assert_allclose(r['comparisons'][p+'_'+n]['point'],r['mse'][2][j]-r['mse'][k][j])
np.testing.assert_equal(fit(np.array([[2,6,3,12],[2,-6,3,12]])),np.array([1.,0.]))
d[48:,:,:,0,1]*=-1
assert analyze(d)['coef']==list(c)
print('first-half-only scaling and disjoint paired comparisons ok')

"""Compare joint estimates to direct resampling of all repetitions at each selected slot."""
from clean_half import *

rng=np.random.default_rng(1957)
a=np.tile(np.array([0,0,1,2,2,2,3]),(5,5,1))
x=rng.integers(0,4,size=(*a.shape,5))
x[...,1]=x[...,0]
z=summarize(x,a,300)
assert z['family']==9 and z['items']['usual_start_first']['direction']=='undefined'
r=np.random.default_rng(SEED)
d=np.zeros((300,5))
for ix in range(5):
    for j in range(5):
        for q in range(300):
            y=np.concatenate([x[ix,j][a[ix,j]==k] for k in r.integers(0,4,size=4)])
            d[q]+=(y==0).mean(0)*4.
def make(v):
    b=v[...,1:3]-v[...,0:1]
    c=v[...,3:5]-v[...,0:1]
    return np.concatenate([np.column_stack((w,w.mean(1))) for w in (b,c,c-b)],axis=-1)
p=make(((x==0).mean((0,1,2))*100)[None,:])[0]
s=make(d)
std=s.std(0,ddof=1)
ok=std>1e-11
crit=np.quantile((abs(s[:,ok]-p[ok])/std[ok]).max(1),.95)
assert abs(crit-z['critical'])<1e-10
for j,m in enumerate(z['items'].values()):
    assert abs(m['pp']-p[j])<1.e-10 and abs(m['se']-std[j])<1.e-10
    if ok[j]:assert np.allclose(m['joint'],p[j]+np.array([-1,1])*crit*std[j])
print('nine simultaneous intervals verified')

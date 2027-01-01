"""Check shared draws with repeated initial slots and incomplete bootstrap chunks."""
import numpy as np
from clean_better import statistics, SEED

rng=np.random.default_rng(2121)
groups=[rng.integers(0,4,size=19) for _ in range(25)]
groups=[np.unique(a,return_inverse=True)[1] for a in groups]
x=rng.integers(-1,2,size=(25,19,2,2,2))
x[...,0,0,1] = -x[...,0,0,0]
r=statistics(groups,x,305)
d=np.zeros((305,2,2,2))
gen=np.random.default_rng(SEED)
for g,y in zip(groups,x,strict=True):
    n=1+g.max()
    for k in range(len(d)):
        picked=gen.integers(0,n,size=n)
        d[k]+=4*np.concatenate([y[g==m] for m in picked]).mean(0)
def values(a):
    return np.concatenate((a,a.mean(axis=-1,keepdims=True)),axis=-1).reshape(-1,12)
pts=values(x.mean((0,1))*100)[0]
sim=values(d)
se=sim.std(0,ddof=1)
nz=se>1.e-11
crit=np.quantile((abs(sim[:,nz]-pts[nz])/se[nz]).max(1),.95)
assert np.isclose(crit,r['critical'])
assert r['family']==12 and r['items']['fplain_average']['direction']=='undefined'
for j,item in enumerate(r['items'].values()):
    assert abs(item['pp']-pts[j])<1.e-11 and abs(item['se']-se[j])<1.e-11
    if nz[j]:assert np.allclose(item['joint'],pts[j]+np.array([-1,1])*crit*se[j])
print('12 intervals OK',crit)

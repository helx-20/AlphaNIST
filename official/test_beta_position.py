"""Independent enumeration checks all 20,000 positions and the last boundary."""
from beta_position_raw import measure,CUTS,scale
import numpy as np, math

n=1000
rng=np.random.default_rng(14)
a=rng.normal(size=(n,20,7,8))
a[:,:,6]=1
a[:,:,5]=rng.uniform(.01,.8,size=(n,20,8))
a[:,:,1]=1
a[:,:,3]=1
b=a.copy()
b[:,:,2]=rng.normal(size=(n,20,8))
w=np.vstack([a[::200,0,5],scale([1,2,3,.75,1,2,3,.9])])
before=a[:,:,5,3].ravel().tolist()+[float(w[-1,3])]
for coef in (.0024,0.):
    d=measure(a,b,coef,w)[0]
    assert (d['begin'],d['end'])==(0,n)
    for (i,j),row in zip(CUTS,d['parts'],strict=True):
        positions=[p for p in range(20000) if i<=p%20<j]
        moves=[math.log(before[p+1]/before[p]) for p in positions]
        applied=[(a[p//20,p%20,2,3]+b[p//20,p%20,2,3])/2-coef for p in positions]
        assert row['count']==len(positions)==row['active']
        assert abs(sum(moves)-row['log_change'])<1.e-9 and abs(sum(map(abs,moves))-row['log_abs'])<1.e-8
        assert sum(x*y>0 for x,y in zip(moves,applied))==row['against']
        assert abs(row['grad'][2]-coef*row['grad'][3]-sum(applied))<1.e-8
        assert sum(x>0 for x in moves)==row['rising']
for arr in (w[::-1],w[:-1],w+1):
    try:measure(a,b,0.,arr)
    except AssertionError:continue
    raise AssertionError('bad path')
b[3,15,5,3]+=.01
try:measure(a,b,.0024,w)
except AssertionError:pass
else:raise AssertionError('different ranks')
print('POSITION_OK')

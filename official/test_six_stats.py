"""Check every deletion against explicit cross-pairs, with differing archive baselines."""
import numpy as np
from six_stats import ARMS,PAIRS,compare,pairlaw,joint


def summarize(x,s,u):
    d=x@x.swapaxes(-1,-2)
    other=x@x.sum(0).swapaxes(-1,-2)-d
    return [dict(self=a,other=b,shuffle=c,order=e) for a,b,c,e in zip(d,other,s,u,strict=True)]


def direct(x,s,u):
    n=len(x)
    h=x[:,None]@x[None].swapaxes(-2,-1)
    cross=h[~np.eye(n,dtype=bool)].mean(0)
    var=np.sum((x-x.mean(0))**2,axis=-1).sum(0)/(n-1)
    var[2]+=u.mean(0)/2
    return var,cross,s.mean(0),u.mean(0)


rng=np.random.default_rng(130118)
h=4
n=9
x=rng.normal(size=(h,n,3,6,13))+.5+rng.normal(size=(h,1,3,1,13))*np.arange(h)[:,None,None,None,None]
s,u=rng.uniform(.1,2,(2,h,n,6))
groups=[summarize(*v) for v in zip(x,s,u,strict=True)]
check=compare(groups,300)
assert len(check['verdict'])==45
for f,number in [('raw',300),('matched',270)]:
    assert len(check[f]['items'])+len(check[f]['missing'])==number
for a,b in PAIRS:
    ix=[ARMS.index(k) for k in (b,a)]
    v,c,q,w=pairlaw(groups,a,b)
    for i in range(h*n+1):
        parts=[]
        for g in range(h):
            ids=np.arange(g*n+1,g*n+n+1)!=i
            parts.append(direct(x[g,ids][:,:,ix],s[g,ids][:,ix],u[g,ids][:,ix]))
        for original,calc in zip((v,c,q,w),zip(*parts,strict=True),strict=True):
            np.testing.assert_allclose(original[i],np.mean(calc,0),atol=1.e-12)
    gain=(v[:,2,1]-v[:,2,0])/v[:,2,0]
    leave=gain[1:].reshape(h,n)
    std=np.sqrt((n-1)/n*np.sum((leave-leave.mean(1,keepdims=True))**2))
    r=check['raw']['items'][a+b+'_update_variance']
    np.testing.assert_allclose([r['point'],r['se']],[gain[0],std],atol=1.e-12)
    for k,j in (('sweep',0),('mini',0),('update',2)):
        key=a+b+'_'+k
        info=check['factors'][key]
        B,C,A=c[0,j,0,0],c[0,j,0,1],c[0,j,1,1]
        V,U=v[0,j]+(q[0] if k=='mini' else 0.)
        scale=B/C
        assert B>0 and C>0
        direct_ratio=(U*scale**2+A*scale**2-2*scale*C+B)/V
        np.testing.assert_allclose([info['matched']['var'],info['matched']['error']],
                                   [U*scale**2/V,direct_ratio],atol=1e-11)
        for goal,value in [('gain',1.),('half',.5)]:
            for label,t in [('error',direct_ratio),('var',U*scale**2/V)]:
                y=check['matched']['items'][key+'_'+goal+'_'+label]
                assert (t<value)==(y['point']>0)
# Exact-zero effects and collinear direction must not become evidence.
sample={'zero':np.zeros(1+h*n),'move':np.arange(1+h*n)}
r=joint(sample,['absent'],h,n,3,1000)
assert sorted(r['missing'])==['absent','zero'] and r['items']['move']['se']>0
# Introduce a negative cross-pool inner product.
x[:,:,0,0]=rng.normal(size=(h,n,13))
x[:,:,0,0]-=x[:,:,0,0].mean(1,keepdims=True)
x[:,:,0,0]*=20
neg=compare([summarize(*v) for v in zip(x,s,u,strict=True)],300)
assert not neg['verdict']['WR_sweep']['direction'] and 'WR_sweep_projection' in neg['raw']['missing']
print('15 pairs × 37 explicit cross sums, 45 projected ratios, 300+270 family, missing terms OK')

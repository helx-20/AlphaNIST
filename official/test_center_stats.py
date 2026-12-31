"""Recover means, variances and off-diagonal terms from synthetic full vectors."""
import numpy as np
from center_stats import pairrows,compare,PAIRS,ARMS
from cache_stats import moments

rng=np.random.default_rng(736)
x=rng.normal(size=(27,3,4,61))+0.4
s=rng.random((len(x),2,4))
rows=[dict(self=v@v.transpose(0,2,1),other=v@(x.sum(0)-v).transpose(0,2,1),
           shuffle=t[0],order=t[1]) for v,t in zip(x,s,strict=True)]
z=compare(rows,800)
assert z==compare(rows,800)
assert len(z['items'])==120 and not z['missing']
for a,b in PAIRS:
    p=a+'_'+b
    cols=[ARMS.index(b),ARMS.index(a)]
    var,cross,q,w=moments(list(pairrows(rows,a,b)))
    for i in range(len(x)+1):
        mask=np.arange(len(x))!=i-1
        sub=x[mask][:,:,cols,:]
        a2=sub.var(0,ddof=1).sum(-1)
        a2[2]+=s[mask,1].mean(0)[cols]/2.
        np.testing.assert_allclose(a2,var[i],atol=2e-12)
        out=sum(v@(sub.sum(0)-v).transpose(0,2,1) for v in sub)/(len(sub)*(len(sub)-1))
        np.testing.assert_allclose(out,cross[i],atol=2e-12)
    item=z['items']
    for metric in ('sweep','mini','update'):
        k=int(metric=='update')*2
        direct=x[:,k,cols,:]
        values=direct.var(0,ddof=1).sum(-1)
        if metric=='mini':
            values+=s[:,0].mean(0)[cols]
        if metric=='update':
            values+=s[:,1].mean(0)[cols]/2.
        diff=direct[:,1]-direct[:,0]
        offset=sum(u@t for i,u in enumerate(diff) for j,t in enumerate(diff) if i!=j)/(len(diff)*(len(diff)-1))
        pre=p+'_'+metric+'_'
        for name,v in [('variance',np.diff(values)[0]),('error',np.diff(values)[0]+offset)]:
            np.testing.assert_allclose(item[pre+name]['point'],v/values[0],atol=1e-12)
        gate=z['gate'][p+'_'+metric]
        assert gate['improves']==all(item[pre+k]['hi']<0 for k in ('variance','error'))
        assert gate['halves']==all(item[pre+k]['hi']<-.5 for k in ('variance','error'))
print('6 pairs, 168 full/deleted samples, all changes, 120 joint intervals ok')

import center_stats
from center_signal import inspect
r=inspect(rows,center_stats,800)
assert r['family']==108 and r['seed']==1188096 and len(r['detail'])==18
assert len(r['items'])+len(r['skipped'])==108
for a,b in PAIRS:
    for t in ('sweep','update'):
        h=r['detail'][a+b+'_'+t]
        np.testing.assert_allclose([h['B'],h['C']],[z['items'][a+'_'+b+'_'+t+'_'+k]['point'] for k in ('B','C')])
print('108 matched-strength endpoints verified')

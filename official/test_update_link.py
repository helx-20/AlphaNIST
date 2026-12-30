"""Compare with fitting directly on the original vectors and both held-out permutations."""
import numpy as np
import torch
from update_link_gram import capture
from update_link_stats import one,report

rng=np.random.default_rng(1151097)
for m in (3,4):
    n=17
    methods=list('PXS') if m==3 else list('PRWC')
    d=dict(index=list(range(n)),methods=methods,rows={})
    manual={}
    for i,k in enumerate(methods):
        u=rng.normal(size=(n,31))+7.
        s=np.exp(rng.normal(size=31))
        v=rng.normal(size=(2,n,31))+(i-1.8)*u*s+13.
        y=v.mean(0)
        r=capture(*map(torch.from_numpy,(u,y,s)))
        r['order']=((v[0]-v[1])**2).sum(1)/2
        d['rows'][k]=r
        manual[k]=(u,v,s)
    for j in range(-1,n):
        stats,table=one(d,j)
        for k,(x,v,s) in manual.items():
            for tag,feature in [('raw',-x),('scaled',-x*s)]:
                pred=[]
                base=[]
                scales=[]
                for i in range(n):
                    if i==j:
                        continue
                    mask=(np.arange(n)!=i)&(np.arange(n)!=j)
                    a=feature[mask]
                    b=v[:,mask].mean(0)
                    dx=a-a.mean(0)
                    slope=max(0.,(dx*(b-b.mean(0))).sum()/(dx**2).sum())
                    bi=v[:,i]-b.mean(0)
                    pred.append(bi-slope*(feature[i]-a.mean(0)))
                    base.append(bi)
                    scales.append(slope)
                q=table[k][tag]
                t=1.-np.square(pred).sum()/np.square(base).sum()
                np.testing.assert_allclose([q['single'],stats[k+'_'+tag],*q['range']],
                                            [t,t,min(scales),max(scales)],atol=1e-9)
                u=1.-np.square(np.mean(pred,1)).sum()/np.square(np.mean(base,1)).sum()
                np.testing.assert_allclose(q['average'],u,atol=1e-9)
    for k,(x,v,s) in manual.items():
        v=v-3*x*s
        y=v.mean(0)
        d['rows'][k].update(capture(*map(torch.from_numpy,(x,y,s))))
    t=report(d,199)
    assert t['family']==m*3 and t['critical']>0
print('3 and 4 arms, raw and scaled, all 36 nested fits and 2 held-out orders checked')

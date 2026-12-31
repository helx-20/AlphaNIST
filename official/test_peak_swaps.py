"""Independently check decomposition, fractional ties, same-stratum AUC and paired signs."""
from peak_swaps import *
import numpy as np


def test():
    rng=np.random.default_rng(126001)
    n=600
    q=rng.choice(5,n)
    unit=np.arange(n)//2
    g=np.arange(n)//60
    c=dict(y=np.choose(q,[1,1,2,0,0]),any=(q==0)|(q==3),contact=(q==0),task=g%5)
    s={k:rng.integers(0,13,n)/12. for k in NAMES}
    v=stats(s,c,unit,g,100,500)
    assert v['meta']['units']==300
    w={}
    for name,x in s.items():
        y=(x[::2]+x[1::2]).repeat(2)/2.
        mask=[]
        for i,h in enumerate(g):
            b=y[g==h]
            k=6-int((b>y[i]).sum())
            mask.append(np.clip(k/int((b==y[i]).sum()),0,1))
        w[name]=np.array(mask)
        cases=[]
        for j in np.unique(g):
            a=y[(q==3)&(g==j)]
            b=y[(q==4)&(g==j)]
            cases.extend((int(p>r)+.5*(p==r)) for p in a for r in b)
        np.testing.assert_allclose(v['methods'][name]['peak_auc'],np.mean(cases))
    for left,right in TESTS:
        for i in range(5):
            u=q==i
            a,b=w[left],w[right]
            row=v['swaps'][left+'_'+right][0]
            for tag,h in [('enter',np.maximum(a-b,0)),('leave',np.maximum(b-a,0)),('same',np.minimum(a,b))]:
                np.testing.assert_allclose(row[tag][TYPES[i]],h[u].sum())
        for tag,h in zip(OUT,[q<3,q==0,q==3,q<4],strict=True):
            z=v['intervals'][left+'_'+right+'_'+tag]
            np.testing.assert_allclose(z['diff'],(w[left]-w[right])[h].sum(),atol=1e-10)
    assert auc(np.ones(n),q==0,g,q<2)==.5
    print('Fractional nominations, ten strata, pairwise AUC and 12 directions matched')


if __name__=='__main__':
    test()

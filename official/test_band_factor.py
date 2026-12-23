"""Synthetic checks for timing, empty strata, repeated scores and the crossed comparison."""
import numpy as np

from band_factor import bands, mix, estimates, segment, measure, compare, CELLS, FIELDS
from duration_forward import totals, report


def direct(order,history):
    g=bands(order)
    n,k,w,f=history[:4]
    ans=[]
    for i in range(len(n)):
        keep=(g==g[i])&(np.arange(len(n))!=i)
        if w[keep].sum()==0:
            keep=np.arange(len(n))!=i
        ans.append(f[keep].sum()/w[keep].sum())
    ref=np.array(ans)
    return ref,(k+8*ref)/(n+8)


def test():
    rng=np.random.default_rng(60188)
    m=96
    allsame=np.full(m,1/m)
    full=mix(np.arange(m,dtype=float)+1.)
    p=mix(rng.uniform(size=m))
    x=rng.integers(0,11,size=m).astype(float)
    x[:5]=[2,0,0,1,4]
    y=rng.binomial(x.astype(int),.2).astype(float)
    y[0]=1
    h=np.stack((x,y,x/(m*full),y/(m*full),x*57,x*57/(m*full)))
    for score in (allsame,full,p):
        a,b,fallback=estimates(score,h,True)
        if score is full:
            assert fallback>0
        for v,ref in zip((a,b),direct(score,h),strict=True):
            np.testing.assert_allclose(v,ref,atol=1.e-14,rtol=0)
        h2=h.copy()
        h2[[1,3],0]*=0
        c,d,_=estimates(score,h2,True)
        np.testing.assert_allclose(c[0],a[0],atol=1.e-14)
        assert b[0]>d[0]
        if score is allsame:
            u,_,_=estimates(score,h,False)
            assert len(np.unique(u))==1
    count=rng.integers(10,20,size=m)
    unsafe=rng.integers(0,3,size=m)
    timeout=rng.integers(0,2,size=m)
    hist=np.stack((count,unsafe,timeout,count*100+timeout*250))
    for law in (allsame,full):
        row=measure(hist,p,law,np.zeros(m))
        prop=(unsafe+timeout)@p/(count@p)
        np.testing.assert_allclose(row['brier'],prop,rtol=1.e-13)
        if law is allsame:
            np.testing.assert_allclose([row['top1'],row['top10']],[.01,.1],rtol=1.e-12)
        alt=report(totals(hist,p,allsame,law))
        np.testing.assert_allclose(row['rates']['per_10k'],[*alt['raw_per_10k'],alt['effective_per_10k'][0]])
    for entry in compare(hist,p,full,full,h)['modes'].values():
        assert tuple(entry['cells'])==CELLS
        for key in ('interaction','ranking','ranking_local'):
            np.testing.assert_allclose([entry['deltas'][key][v] for v in FIELDS],0,rtol=0,atol=1.e-14)
    rows=[{'when':np.array([0,2,401,410,411,500,501,502,851])}]*2
    spent=[{'when':np.array([0,2,3,400,410,410,411])},{'when':np.array([0,2,411])}]
    data,log=segment(rows,spent,410,851)
    assert [z['when'].tolist() for z in data]==[[501],[411,500,501]]
    assert [l['excluded'] for l in log]==[2,0]
    print('time and shared draws, band exclusion, factorial signs and failure weights checked')


if __name__=='__main__':
    test()

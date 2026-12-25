"""Regression checks for slope with intercept and identical-slot contrasts."""
import numpy as np

from sprint_stats import design, FULL, OLD, contrast, analyze


def main():
    for n in (4,8):
        mat=design(n)
        x=np.arange(1,n+1)
        np.testing.assert_allclose((mat@(x*3+15))[-3:],[(n+1)*1.5+15,3,3*n/2])
        np.testing.assert_allclose((mat@np.ones(n))[-3:],[1,0,0],atol=1.e-12)
        np.testing.assert_allclose(mat[-2]@(x*x),np.polyfit(x,x*x,1)[0],atol=1.e-12)
    rng=np.random.default_rng(765)
    keys=sorted({(k,a) for i,j,n in FULL for k in (i,j) for a in range(73,73+n)})
    y=rng.normal(size=(11,len(keys)))
    rows,results=contrast(y,keys,FULL)
    assert len(keys)==32 and len(set(rows))==47
    for k in ['mean','slope','shift']:
        np.testing.assert_allclose(results[:,rows.index('sprint_plain_'+k)],
                results[:,rows.index('sprint_price_'+k)]+results[:,rows.index('price_plain_'+k)],atol=1.e-12)
    tags=[(m,a) for m in ('plain','price') for a in range(73,81)]
    data={k:rng.random((5,5,24))<.8 for k in tags}
    data['plain',75]=data['price',75]
    slots=np.arange(5*5*24,dtype=np.int64).reshape(5,5,24)//2
    res=analyze(data,slots,True)
    assert res['undefined']==['price_plain_75'] and res['items']['price_plain_75']['single'] is None
    a=np.array([data['price',i].mean()-data['plain',i].mean() for i in range(73,81)])*100.
    np.testing.assert_allclose(res['items']['price_plain_slope']['pp'],np.polyfit(np.arange(8),a,1)[0])
    print('SPRINT_STAT_OK')


if __name__=='__main__':
    main()

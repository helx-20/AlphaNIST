"""Enumerate missing outcomes and check proposal changes against a known finite law."""
from itertools import product
from pick_tables import compare,table,bounds,DIFFS
import numpy as np


def main():
    task=np.array([0,1,2,3,4,0,1])
    p=.2/np.bincount(task)[task]
    q=dict(W=np.array([1,2,3,3,2,5,4])/20.,R=np.array([4,2,4,3,2,4,1])/20.,
           parent=np.full(7,1/7.),target=p)
    f=np.array([0,1,2,3,4,5,6])/10.
    rows={}
    for c in 'WR':
        n=np.rint(q[c]*200).astype(int)
        y=np.rint(n*f).astype(int)
        zeros=n*0
        rows[c]=np.stack([n,zeros,n,y,y,zeros])
        data=table(task,p,q,c,rows[c])
        v=data['rows']['failed']
        for m,x in q.items():
            known=[x@f,((p/x)**2*f)@x]
            for z,value in zip(('raw','second'),known,strict=True):
                np.testing.assert_allclose(v[z]['scores'][m],[value]*3,atol=1e-13)
        for a,b in DIFFS:
            h=v['second']['diffs'][a+'_'+b][0]
            # Exact variance for a random start and a binary outcome.
            def variance(x):
                mean=p@f
                return sum(x*(f*(p/x-mean)**2+(1-f)*mean**2))
            assert abs(h-variance(q[a])+variance(q[b]))<1e-14
    z=compare(p,task,q,rows)['change']['failed']
    assert abs(z['elsewhere'])<1.e-12 and abs(z['table']-(q['W']-q['R'])@f)<1.e-12
    r=np.random.default_rng(113890)
    for _ in range(100):
        h=r.standard_normal(7)
        y=r.integers(0,5,7)
        u=r.integers(0,3,7)
        n=int(3+y.sum()+u.sum())
        x=[sum(h*(y+z))/n for z in product(*(range(v+1) for v in u))]
        est=bounds(h,y,u,n)
        np.testing.assert_allclose(est,[x[0],min(x),max(x)],atol=1e-14)
    print('known variance, cross-table first and second moments and 100 enumerated censoring intervals checked')


if __name__=='__main__':
    main()

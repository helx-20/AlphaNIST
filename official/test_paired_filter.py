"""Boundaries, ties, conditional thinning and an exact random reference."""
import numpy as np
from itertools import combinations,product
from paired_filter import measure,complete,half,random_half,net_cost,features,fit,predict


def test():
    e=np.repeat([91,101,109],[4,3,1])
    src=np.array([2,5,1,0,2,1,3,1])
    score=np.array([2,3,2,2,1,1,1,2])
    h=half(e,src,score)
    np.testing.assert_array_equal(np.flatnonzero(h),[1,3,5])
    np.testing.assert_array_equal(complete(e,np.array([650,651,650,650,641,650,631,650]),0,1000),
                                  [False]*4+[True]*4)
    np.testing.assert_array_equal(complete(e,np.array([0,1,1,1,4,4,4,3]),1,999),
                                  [False]*4+[True]*4)
    d=np.arange(1.,9.)
    g=np.array([7.,8.,14.,8.,7.,9.,12.,14.])/10.
    k,c=random_half(e,d,g)
    groups=[list(combinations(v,len(v)//2)) for v in [range(4),range(4,7),range(7,8)]]
    poses=[np.array(sum(m,())) for m in product(*groups)]
    dd=np.array([d[v].sum() for v in poses])
    gg=np.array([g[v].sum() for v in poses])
    np.testing.assert_allclose([k@d,k@g,c],[dd.mean(),gg.mean(),np.cov(dd,gg,ddof=0)[0,1]])
    np.testing.assert_allclose(net_cost(7,21,k@d,k@g,c),((1+dd/21)*(1-gg/7)-1).mean())
    x=features([.15]*8,np.ones(8),np.full(8,44))
    bits=np.arange(8)%2
    pred=fit(x,bits,d)
    a,b,count=predict(pred,x)
    np.testing.assert_allclose(a,.5)
    np.testing.assert_allclose(b,d.mean())
    assert (count==8).all()
    y=features([.22],[2.],[61])
    p,t,n=predict(pred,y)
    assert (n==0).all() and p[0]==.5 and t[0]==d.mean()
    example=dict(event=e,source=src,score=score,x=x,weight=np.ones(8),flag=bits.astype(bool),
                 d=d,copy=d,cross=np.zeros(8))
    ref=dict(mass=10.,weight=100.,square=100.,once=10.,base=200.,extra=36.,split=8,
             opposite_w2=4.,opposite=4)
    result=measure(example,pred,ref,ref)['rows']
    assert result['original']['different']==3.
    assert result['original']['thin']==result['original']['n']==3
    assert result['original']['g']==.75
    assert result['all']['different']==4
    print('Whole list boundaries, sparse cells, ties, and exact finite-population product checked')


if __name__=='__main__':
    test()

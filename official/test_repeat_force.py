import numpy as np
from repeat_force import one,order,compare


def row(f,l,arm=False):
    n=len(f)
    x=np.zeros((n,21))
    x[:,7]=f
    g=np.zeros((n,15))
    g[:,0]=arm
    b=np.array([False,False,f[-1]>50,False,l==0,False])
    return x,g,n,b


def test():
    d=[]
    for i,f in enumerate([50.0001,55,55.001,70,70.0001,100,100.001]):
        for j,u in enumerate([0,5,5.1,25,25.1,45,45.1,50]):
            for n in (1,2,3):
                for m in (1,2,3):
                    a=row([1.]*(n-1)+[f],1,True)
                    b=row([0.]*(m-1)+[u],0)
                    t=one(a,b,1 if n==1 else 5)
                    assert (t['paired'] is None)==(m<n)
                    if m>=n:
                        assert t['paired']==(u if m==n else 0)
                    assert t['peak']==f and t['safe']==u and t['signal']==t['arm']==1
                    assert not t['cmd'] and not t['point'] and not t['jump']
                    d.append(dict(t,side=i%2,task=j%5))
    r=compare(d)
    g=r['bands']['force']
    np.testing.assert_equal(g['grid'],[[36]*4]*3+[[18]*4])
    assert g['common']==336 and g['missing']==168 and g['trigger_step']==504
    assert r['timing']['force']['same']==168
    assert [order(i,j) for i,j in [(0,0),(1,2),(3,3),(2,1),(0,1),(1,0)]]==[3,0,1,2,3,3]
    print('matched 504 pairs, boundaries and unobserved endpoints')


if __name__=='__main__':
    test()

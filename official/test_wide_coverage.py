from wide_coverage import pair,aggregate
import numpy as np


def brute(k,b,w,n):
    v=[{j:0. for j in range(n)} for _ in range(2)]
    for i,side,x in zip(k,b,w,strict=True):
        v[int(side)][i]+=float(x)
    a,c=v
    mass=sum(w.astype(float))
    s=[x+y for x,y in zip(a.values(),c.values(),strict=True)]
    r=pair(k,b,w,n)
    assert np.isclose(r['mass'],mass)
    assert r['slots']==sum(u>0 for u in s)
    if mass:
        assert np.isclose(r['ess'],mass**2/sum(x**2 for x in s))
        assert np.isclose(r['top_share'],sum(sorted(s,reverse=True)[:(n+99)//100])/mass)
    else:
        assert r['ess'] is r['top_share'] is None
    x,y=sum(a.values()),sum(c.values())
    if x>0 and y>0:
        overlap=sum(min(a[j]/x,c[j]/y) for j in a)
        match=sum(a[i]*c[j] for i in a for j in c if i==j)/(x*y)
        assert np.isclose(r['overlap'],overlap) and np.isclose(r['match'],match)
    else:
        assert r['overlap'] is r['match'] is None


def test_coverage():
    rng=np.random.default_rng(97113)
    for j in (1,3,100,101,201):
        for n in (0,1,2,16,300):
            for b in (np.ones(n,bool),np.zeros(n,bool),rng.random(n)>.5):
                brute(rng.integers(j,size=n),b,rng.uniform(.2,2.4,size=n).astype(np.float32),j)
    x=np.array([0,0,0,1,2,2,3,4,4,4])
    data=dict(slot=x,early=x%2==0,second=np.arange(10)%2==0,restarted=np.arange(10)%3==0,
              loss=np.ones(10),raw=np.arange(1,11,dtype=float))
    z=aggregate(np.arange(5),data)[-1]['cells']
    assert z['all']['all']['loss']['ess']==100/24
    assert z['all']['all']['loss']['both_slots']==3
    assert z['restarted']['all']['failures']==4 and z['fresh']['early']['failures']==6
    print('75 paired cases and cross-class checks passed')


if __name__=='__main__':
    test_coverage()

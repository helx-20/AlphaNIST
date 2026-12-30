"""Pairing and changed outcomes, including multiple lanes for the same start."""
from collections import Counter
import numpy as np
from road_cases import pair,describe,TAGS,PATTERNS


def reject(fn,*a):
    try:fn(*a)
    except AssertionError:return
    raise AssertionError('expected rejection')


def go():
    rng=np.random.default_rng(1171911)
    for j in range(200):
        x=rng.integers(0,5,5+j,dtype=np.int8)
        y=rng.integers(0,5,5+j,dtype=np.int8)
        v=pair(x,y)
        counts=Counter(zip(x,y))
        assert v['table']==[[counts[i,k] for k in range(5)] for i in range(5)]
        assert v['delta']==sum(y==0)-sum(x==0) and v['repeat']==sum((x>0)&(y>0))
    for v in (-1,5):
        b=x.copy()
        b[0]=v
        reject(pair,b,x)
        reject(pair,x,b)
    reject(pair,x,x[:1])
    reject(pair,x,x.astype(float))
    u=np.repeat(np.arange(-1,5),[102004,292,55,4,8,37]).reshape(5,8,2560)
    a=np.zeros((5,8,2560,3),np.int8)
    a[u>=0]=1
    n=np.ones_like(a,dtype=int)
    ids=sum(PATTERNS.values(),())
    g=dict(zip(ids,np.array_split(np.flatnonzero(u==4),11),strict=True))
    assert len(g)==11
    k=describe(a,100,a,n,u,g)
    assert all(r['own']['failed']==396 for r in k.values())
    b=a.copy().reshape(-1,3)
    b[:5]=4
    b[g[2]]=0
    b=b.reshape(a.shape)
    r=describe(a,104,b,n,u,g)
    for m in TAGS:
        assert r[m]['ids']['R02']['results']==[0]*4
        assert r[m]['own']['failed']==397 and r[m]['own']['delta']==-1
        assert r[m]['own']['loss']==5 and r[m]['own']['recover']==4
    reject(describe,a,100,b,n,u,g)
    reject(describe,a,104,b,n,u,dict(g,extra=[0]))
    reject(describe,a,104,b,n,np.roll(u,1),g)
    reject(describe,a,104,b,n*376,u,g)
    print('200 matrices and a full 102400 trial panel verified')


if __name__=='__main__':go()

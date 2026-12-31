"""Literal per-prefix enumeration against vectorized time-bucket matching."""
from itertools import product
import numpy as np
from phase_signal import clock,table,summary,H


def test_clock():
    # Action-end warning, hidden peak, simultaneous peak, equality, and quiet steps.
    choices=((0.,0.),(1.,6.),(51.,3.),(65.,8.),(50.,5.),(51.,5.))
    histories=[p for m in range(1,6) for p in product(choices,repeat=m)]
    n=np.array([len(p) for p in histories])
    z=np.zeros((n.sum(),32),np.float32)
    z[:,0],z[:,-1]=np.array([v for p in histories for v in p]).T
    halt,yes=clock(z,n,z[:,-1])
    def first(p):
        for t,(x,end) in enumerate(p[:-1],1):
            if end>5:
                return t,False
            if x>50:
                return t,True
        return len(p),False
    assert [first(p) for p in histories]==list(zip(halt,yes,strict=True))
    return len(n)


def test_groups():
    rng=np.random.default_rng(23451)
    n=rng.integers(1,81,950)
    b=rng.integers(0,5,len(n))
    k=rng.integers(0,5,len(n))
    c=rng.integers(0,5,len(n))
    a=rng.choice([0.,1.,5.,8.,60.],(n.sum(),2),p=[.48,.20,.20,.05,.07])
    a[:,1]=np.minimum(a[:,1],15)
    end=n.cumsum()-1
    a[end[c==1],1]=56.
    z=np.zeros((n.sum(),32))
    z[:,30:]=a
    halt,yes=clock(z,n,z[:,31])
    rows=table(b,k,n,halt,yes,c)
    assert len(rows)==len(set(zip(b[yes],k[yes],halt[yes],strict=True)))
    for row in rows:
        t=row['t']
        pool=np.flatnonzero((b==row['bank'])&(k==row['task'])&(n>t))
        s=[[],[]]
        for i in pool:
            start=end[i]+1-n[i]
            pre=a[start:start+t]
            if (pre[:,1]>5).any() or (pre[:-1,0]>50).any():
                continue
            s[int(pre[-1,0]>50)].append(i)
        for j,col in enumerate(('r','a')):
            v=row[col]
            assert len(s[j])==v['n']
            assert v['f']==[sum(c[i]==1 and n[i]-t<=h for i in s[j]) for h in H]
    d=summary(rows)
    assert 0<d['support']<d['cells'] and d['all']['n']==yes.sum()
    assert (summary([])['expected']==[0.,0.,0.,0.])
    return d['cells']


if __name__=='__main__':
    print('Checked histories, risk sets',test_clock(),test_groups())

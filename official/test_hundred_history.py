"""Enumerate cross-time and cross-trial pairs and reconcile the signed transition table."""
from hundred_history import repeat,transition,measure
import numpy as np


def test():
    rng=np.random.default_rng(103029)
    for i in range(100):
        u=np.array([1,1,2,4,4,4,4,8,9,9,12,12,12])
        rng.shuffle(u)
        a=rng.random((len(u),4))<i/99.
        r=repeat(a,u)
        same=other=eligible=0
        for z,j in enumerate(u):
            choice=[k for k,x in enumerate(u) if x==j and k!=z]
            if not choice:
                continue
            for t in range(4):
                if not a[z,t]:
                    continue
                eligible+=1
                for w in range(4):
                    if t!=w:
                        same+=int(a[z,w])
                        other+=sum(int(a[k,w]) for k in choice)/len(choice)
        assert r['same']==same and r['events']==eligible
        np.testing.assert_allclose(r['other'],other)
        d=measure(a[None,None,:,:].astype(int),u[None,None,:])
        s=d['slot_view']
        t=np.array(s['only_once'])[0]
        for j in range(1,5):
            assert t[j]==sum((a[u==v].sum()==1) for v in set(u) if (u==v).sum()==j)
            for l in range(5):
                picks=[a[u==v] for v in set(u) if (u==v).sum()==j and a[u==v].any(0).sum()==l]
                assert len(picks)==s['ages'][0][j][l]
                assert sum(g.sum() for g in picks)==s['events'][0][j][l]
        assert d['repeat']==[r['hist']]
        x=a.sum(1)
        y=rng.integers(5,size=len(x))
        e=transition(x,y)
        v=[sum(f)/4 for f in (x[y==0],-y[x==0],(x-y)[(x*y)>0])]
        assert v==e['per_point'] and sum(v)==e['net']
        assert transition(y,x)['matrix']==np.array(e['matrix']).T.tolist()
    assert repeat(np.ones((1,4)),np.array([0]))['eligible']==0
    print('100 cross-trial enumerations, same-slot denominators and signed 5x5 transitions passed')


if __name__=='__main__':
    test()

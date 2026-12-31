"""Independent finite differences. Vary the mass of a complete slot with unequal repeats."""
import numpy as np
from peak_yield import study,compare,ARMS,TYPES,KEYS
from peak_panel import efficiency


def direct(block,score,c,mass):
    p=mass/np.bincount(block,mass)[block]/len(np.unique(block))
    t=c['n']
    out=[]
    for k in ARMS:
        for label in TYPES:
            f=c['y']!=0 if label=='failure' else c['contact']
            a=[]
            for arm in ['base',k]:
                v=score[arm]
                q=.5*p+.5*mass*v/np.bincount(block,mass*v)[block]/len(np.unique(block))
                variance=q@((p/q*f-p@f)**2)
                a.append((q@f,(q@f)/(q@t),variance*(q@t)))
            x,y=a
            out.extend([1.e4*(y[0]-x[0]),1.e6*(y[1]-x[1]),100*(y[2]/x[2]-1)])
    return np.array(out)


def test():
    rng=np.random.default_rng(211)
    n=240
    b=np.repeat(np.arange(5),n//5)
    u=np.arange(n)
    u[1::4]=u[::4]
    u[2::4]=u[::4]
    y=rng.integers(3,size=n)
    c={'y':y,'n':rng.integers(1,376,size=n),'contact':(y==1)&(rng.random(n)<.8),'any':y==1}
    v={k:rng.random(n)[u] for k in ('base',*ARMS)}
    x,d=compare(b,v,c)
    assert np.max(abs(x-direct(b,v,c,np.ones(n))))<1.e-9
    for i in np.unique(u):
        small=(u==i)*.0001
        num=(direct(b,v,c,1+small)-direct(b,v,c,1-small))/.0002
        assert np.max(abs(num-d[u==i].sum(0)))<1.e-6
    for same in (False,True):
        if same:
            v={k:v['base'] for k in v}
        methods={k:dict(proposal=efficiency(b,s,c)) for k,s in v.items()}
        r=study(b,v,c,u,methods,711,600)
        assert r['units']==120 and len(r['items'])==12
        assert (r['critical']==0)==same
        assert all(q['variable']!=same for q in r['items'].values())
    print('120 clusters x 12 derivatives, proposal checks and exact nulls passed')


if __name__=='__main__':
    test()

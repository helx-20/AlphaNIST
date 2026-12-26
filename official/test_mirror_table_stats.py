import numpy as np
from mirror_table_stats import compare,unpack,COLUMNS,AXES,TABLES


def sample(rng,n,shift):
    raw=[]
    uniform=[]
    for i in range(n):
        new=rng.integers(2000,4000)
        ref=rng.integers(160,420)
        c,v,u=60.+rng.normal(),(80.+rng.normal(size=2))*np.array([1.,5.e6]),.9+.1*rng.random()
        g=np.array([[1.,.07+shift,.06+shift],[1.,.039,.04],[1.,.037,.041]])
        g[:,1:]*=v[None,:]
        g*=rng.uniform(.9,1.1,size=g.shape)
        a=np.r_[ref,ref*c,ref*v,new,new*g.ravel()]
        b=ref*np.r_[u*c*(.97-shift/4.),v/u,u,u*u]
        raw.append(a)
        uniform.append(b)
    return unpack(np.array(raw),np.array(uniform))


def direct(x):
    a=x.sum(0)
    c=a[1]/a[0]
    v=a[2:4]/a[0]
    u=(a[5]/a[0])*(a[6:8]/a[0])
    def gap(i):
        return (c+a[i]/a[4])*(v-a[i+1:i+3]/a[4])
    n=c*v
    p,q=gap(10),gap(13)
    return np.stack((n-u,p-u,q-u,p-n,q-n,q-p))/u


def check():
    rng=np.random.default_rng(8703)
    parts=[sample(rng,288,k) for k in (0.,.02,.01)]
    t=compare(*parts)
    assert t['family']==t['defined']==48 and tuple(t['values'])==COLUMNS
    assert all(row['additional'] and row['combined'] for row in t['gate'].values())
    a,b,c=map(direct,parts)
    e=np.concatenate([a,b,c,(b-a)[[2,5]],(c-a)[[2,5]],(c-b)[[2,5]]])
    obs=np.array([[row[k]['value'] for k in AXES] for row in t['values'].values()])
    np.testing.assert_allclose(obs,e,rtol=1.e-10,atol=1.e-11)
    for j,name in enumerate(TABLES):
        g=t['details'][name]
        u=np.array(g['baseline'])
        np.testing.assert_allclose(np.asarray(g['cost'])/u-1.,e[6*j:6*j+3])
    # If a table is repeated, the point difference vanishes, but
    # independently drawn bootstrap weights cannot cancel.
    y=compare(*([parts[0]]*3))
    for t in COLUMNS[-6:]:
        for axis in AXES:
            v=y['values'][t][axis]
            assert v['value']==0 and v['se']>0. and v['joint'][0]<0<v['joint'][1]
    try:
        compare(parts[0][:-1],*parts[1:])
    except AssertionError:
        pass
    else:
        raise AssertionError('missing paired batch admitted')
    print('Three sampling distributions, independent draws and 48 comparisons checked')


if __name__=='__main__':
    check()

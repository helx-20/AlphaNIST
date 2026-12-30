import numpy as np
from repeat_stats import CODES,PAIRS,batch_sums,moments,compare,delta


def verify():
    rng=np.random.default_rng(112724)
    n=23
    tabs={k:.5/n+.5*rng.dirichlet(np.ones(n)) for k in CODES}
    tabs['T']=tabs['X']
    blocks=[]
    for _ in range(2):
        b=np.repeat(np.arange(288),rng.integers(1,10,288))
        i=rng.choice(n,size=len(b),p=tabs['current'])
        t=rng.integers(1,351,len(i))
        v=rng.exponential(size=(len(i),2))
        v[0]=-1.e-5
        rows=batch_sums((i,t,v,b),tabs)
        blocks.append(rows)
        x,y=moments(rows.sum(0))
        for j,k in enumerate(CODES):
            h=tabs[k][i]/tabs['current'][i]
            u=(t@h)/len(i)
            z=(1/h)@v/len(i)
            np.testing.assert_allclose(x[0,j],[u,*z])
            np.testing.assert_allclose(y[0,j],[*z,*(u*z)])
        for j,(a,d) in enumerate(PAIRS):
            np.testing.assert_allclose(delta(rows.sum(0))[0,j],y[0,CODES.index(a)]/y[0,CODES.index(d)]-1)
    s=compare(blocks,[np.array_equal(tabs[a],tabs[b]) for a,b in PAIRS])
    assert s['active']==72 and s['family']==80
    for d in s['contrasts'].values():
        assert d['T_X']['raw']['ci']==[0.,0.]
    print('fixed law, signed rows, paired batch sums and 80 contrasts OK')


if __name__=='__main__':
    verify()

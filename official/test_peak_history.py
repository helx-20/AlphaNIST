import numpy as np
from peak_visits import first_visit
from peak_history import adjust,summary,compare


def test():
    # Two simultaneous draws, two later starts, a right-censored draw and an unvisited slot.
    reset=np.array([[0,0],[1,0],[2,1],[7,2],[12,3],[707,4],[712,1]])
    marks=np.zeros((5,4),int)
    loss=np.array([[0,0,0,1],[705,7,2,0],[710,12,3,0]])
    a,b,c=first_visit(reset,marks,loss,6,2,357)
    assert list(a)==[0,1,3,6,353,-1] and list(b)==[1,0,2,2,-1,-1] and list(c)==[1,5,350,350,-1,-1]
    for i in [0,1]:
        wrong=marks.copy()
        wrong[i,1]=2
        try: first_visit(reset,wrong,loss,6,2,357)
        except AssertionError: pass
        else: raise AssertionError('recovery was admitted')
    rng=np.random.default_rng(765)
    for _ in range(50):
        g=np.repeat(np.arange(15),16)
        t=g//3
        q=rng.random(len(g))
        s=rng.random(len(g))>.2
        y=rng.integers(3,size=(2,len(g)))
        n=rng.integers(1,351,size=y.shape)
        h=(rng.random(len(g))<.2)&s
        j=adjust(q,g,s,h)
        for k in np.unique(g):
            m=s&(g==k)
            d=q[m]*(1+h[m])
            assert np.allclose(d/d.sum(),j[m]/q[m].sum())
        z=summary(t,j,y,n)
        p=np.ones(len(g))/len(g)
        w=np.concatenate([x/x.sum() for x in np.split(j,5)])/5
        r=.5*p+.5*w
        f=y>0
        mu=f.mean()
        target=(r@((p/r*f-mu)**2).mean(0))*(r@n.mean(0))
        assert np.isclose(z['ratio'],target/(mu*(1-mu)*n.mean()))
        a=compare(g,h,s&~h,y)
        ref=np.zeros(2)
        for k in np.unique(g[h]):
            m=s&~h&(g==k)
            if m.any(): ref+=f[:,m].mean(1)*(h&(g==k)).sum()
        assert np.allclose(ref,a['comparison'])
    print('First starts, tied lane order, time window, recovery exclusions and 50 matched histories passed')


if __name__=='__main__':
    test()

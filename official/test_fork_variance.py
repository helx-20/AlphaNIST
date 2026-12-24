"""Enumerate donor, fork and paired-mean identities, including nonzero means."""
import itertools
import numpy as np
from fork_variance import donor,gain,paired_gram


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=2.e-11,atol=2.e-12)


def check():
    r=np.random.default_rng(29117)
    for scale in [0.,.1,1.,2.]:
        mu=r.normal(size=(4,7))*scale
        dev=r.normal(size=(4,7))
        cases=[]
        for s in itertools.product((-1,1),repeat=4):
            x=mu+np.array(s)[:,None]*dev
            z=np.stack([np.delete(x,j,axis=0) for j in range(4)])
            change=(4/3)*z.sum(1)-x.sum(0)
            close(change.mean(0),0.)
            close(np.square(change).sum(1).mean(),donor(x))
            close(np.mean([donor(y) for y in z]),donor(x))
            cases.append(donor(x))
        close(np.mean(cases),np.square(dev).sum()/3+4*np.square(mu-mu.mean(0)).sum()/9)
        for k in (2,4):
            vals=[]
            for s in itertools.product((-1,1),repeat=k):
                children=mu[0]+np.array(s)[:,None]*dev[0]
                vals.append(gain(children))
            close(np.mean(vals),(1-1/k)*np.square(dev[0]).sum())
    for shift in (0.,.5):
        # Cross-check a direct pair enumeration, allowing correlated A and B.
        a=r.normal(size=(8,3))
        b=.6*a+shift
        d=b-a
        q=paired_gram(a@a.T,b@b.T,d@d.T)
        close(q['control'],np.var(a,axis=0,ddof=1).sum())
        close(q['candidate'],np.var(b,axis=0,ddof=1).sum())
        close(q['shift'],np.mean([d[i]@d[j] for i,j in itertools.permutations(range(len(d)),2)]))
        close(q['delta'],q['candidate']-q['control']+q['shift'])
    x=np.array([[-1.],[1.]])
    assert paired_gram(x@x.T,4*x@x.T,x@x.T)['shift']==-1.
    # Nonzero conditional means on displaced prefixes.
    p=r.normal(size=(4,5))
    h=r.normal(size=p.shape)
    mask=1-np.eye(4)
    close((mask@(p+4*h/3)).mean(0)-(p+h).sum(0),-.25*p.sum(0))
    close((4*mask@(p+h)/3).mean(0),(p+h).sum(0))
    print('Verified 4 x 16 signed donor configurations, two/four children, prefix and paired-mean identities')


if __name__=='__main__':
    check()

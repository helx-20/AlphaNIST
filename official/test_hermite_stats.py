"""Direct vector-valued checks of all joint estimands and both centered projections."""
import numpy as np
from hermite_stats import inference,old,calibration,calculate,row


def test():
    gen=np.random.default_rng(7289)
    def any_block():
        left,right=gen.normal(size=(2,8))*.01
        scales=np.stack((np.ones(8),gen.uniform(.15,2.,8)))
        # Two reference clusters and independent fork replicas, with an overlapping nomination.
        r,p,n=35,19,650
        dt=gen.integers(1,50,size=r)
        dur=gen.integers(1,41,size=(p,2))
        keep=gen.random((p,3))>.4
        keep[~keep.any(1),0]=True
        def draw(t):
            g=gen.normal(size=(len(t),8))
            z=.63*g+gen.normal(size=g.shape)
            weight=gen.uniform(.5,2.,len(t))
            xx,yy=(g-t[:,None]*a for a in (left,right))
            def dot(a,b):
                return (a*b)@(scales**2).T*weight[:,None]**2
            terms=np.stack((dot(xx,yy),dot((xx+yy)*.5,z),dot(z,z),dot((xx-yy)/2,(xx-yy)/2)),axis=-1)
            def act(alpha):
                return dot(xx-alpha*z,yy-alpha*z)
            return terms,act
        ref,apply=draw(dt)
        pairs,copies=draw(dur[:,0]-dur[:,1])
        item=row(ref,dt,pairs/4.,dur.mean(1),keep,n)
        alpha=calibration(ref)
        y=calculate(item[None],alpha)[0][0]
        def area(k):
            v=apply(k).mean(0)
            a=dt.mean()*v
            b=[]
            for mark in keep.T:
                b.append((dt.mean()+dur[mark].sum()/(2*n))*(v-copies(k)[mark].sum(0)/(4*n)))
            return a,np.stack(b,axis=1)
        a,u=area(0.)
        b,v=area(alpha)
        np.testing.assert_allclose(y[:,0],b/a-1.,atol=1.e-13)
        for i,exp in enumerate((v/u,v/b[:,None],v/a[:,None])):
            np.testing.assert_allclose(y[:,1+3*i:4+3*i],exp-1.,atol=1.e-13)
        assert np.isclose(y[0,-1]**2,-y[0,0])
        return item
    x=np.stack([any_block() for _ in range(192)]).reshape(2,96,38)
    report=inference(x,.32,reps=315)
    assert report['family']==22 and report['critical']>1.96
    assert old(x).shape==(2,96,14)
    # The double-center subtraction can put the descriptive ratio above one.
    v=x.sum((0,1))[None]
    v[:,7]=1.0001*np.sqrt(v[:,6]*v[:,8])
    assert calculate(v,.02)[0][0,0,-1]>1.
    for idx in [0,1,2,6,8]:
        y=v.copy()
        y[:,idx]=0.
        try:
            calculate(y,.15)
        except AssertionError:
            continue
        raise AssertionError(idx)


if __name__=='__main__':
    test()
    print('HERMITE_STATS_OK')

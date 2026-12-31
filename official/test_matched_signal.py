"""Verify strength matching against direct scaled vectors; include unidentified and zero-moment cases."""
import numpy as np
import law_stats,pick_stats
from matched_signal import compare_values,inspect,piece_stats


def check():
    gen=np.random.default_rng(1085411)
    for _ in range(400):
        a=gen.normal(size=(15,12))
        shift=a.mean(0)
        count=gen.integers(2,22)
        left=gen.normal(size=(count,12))*gen.uniform(.01,10.)
        left+=gen.uniform(.05,1.)*shift-left.mean(0)
        left+=.1*gen.normal(size=12)
        x,y=left.mean(0),shift
        if x@y<0:
            left=-left
            x=-x
        assert x@y>0
        r=np.mean(((a-y)**2).sum(1))
        v=np.mean(((left-x)**2).sum(1))
        vals=map(lambda q:np.asarray([q]),[r,v,y@y,x@x,x@y])
        z,d=compare_values(*vals)
        new=left*d['matched']['factor']
        assert abs((new.mean(0)-y)@y)<1.e-9
        var=np.var(new,axis=0).sum()/r
        mse=np.mean(((new-y)**2).sum(1))/r
        np.testing.assert_allclose([var,mse],[d['matched']['var'],d['matched']['error']],rtol=1.e-10)
        for k,t in [('gain',1.),('half',.5)]:
            assert (var<t)==(z[k+'_var'][0]>0)
            assert (mse<t)==(z[k+'_error'][0]>0)
    b=np.ones(12)
    for f in [1.e-4,.02,.25,.5,1.,7.,1.e4]:
        values,d=compare_values(b,f**2*b,b,f**2*b,f*b)
        np.testing.assert_allclose([d['matched'][k] for k in ('var','error')],[1.,1.])
        assert np.max(abs(values['gain_error']))<1.e-12
    for c in [0.,-2.]:
        assert not compare_values(b,b,b,b,b*c)[1]['matched']
    assert compare_values(b,b,-.8*b,b,b)[0]['half_error'] is None
    for lib in [law_stats,pick_stats,piece_stats]:
        n,k=20,len(lib.ARMS)
        vectors=gen.normal(size=(n,3,k,33))+gen.normal(size=(3,1,33))
        own=vectors@vectors.swapaxes(-1,-2)
        other=vectors@(vectors.sum(0)-vectors).swapaxes(-1,-2)
        raw=[dict(self=x,other=y,order=gen.uniform(size=k),shuffle=gen.uniform(size=k))
             for x,y in zip(own,other,strict=True)]
        z=inspect(raw,lib,2000)
        assert not z['skipped'] and z['family']==18*len(lib.PAIRS)
        for pair in lib.PAIRS:
            j,l=map(lib.ARMS.index,pair)
            for i,t in [(0,'sweep'),(2,'update')]:
                d=z['detail'][''.join(pair)+'_'+t]
                u=vectors[:,i,j]
                var=u.var(0,ddof=1).sum()
                if i==2:
                    var+=np.mean([r['order'][j] for r in raw])/2
                np.testing.assert_allclose(d['left'],var)
                y=vectors[:,i,l]
                c=np.mean([u[a]@y[b] for a in range(n) for b in range(n) if a!=b])
                np.testing.assert_allclose(d['C'],c)
    print('400 direct response equalizations, seven shrinkage examples, weak directions, all three joint families verified')


if __name__=='__main__':
    check()

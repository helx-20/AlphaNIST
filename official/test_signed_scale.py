"""Check signs, paired contrasts, the standard-error formula and sensitivity to bad IDs."""
import numpy as np
from signed_scale import stats,schema


def test(stage):
    _,_,start,arms,pairs=schema(stage)
    rng=np.random.default_rng(17)
    a=rng.normal(size=(96,3,4,8))+np.arange(4)[None,None,:,None]
    d=dict(stage=stage,methods=list(arms),channels=['sweep','first','update'],
           rows=[dict(index=i,coords=x) for i,x in enumerate(a.tolist(),start)])
    result=stats(d)
    assert result['family']==(len(arms)+len(pairs))*24 and 2<result['critical']<5
    for k,r in result['effects'].items():
        for i,b in enumerate(d['channels']):
            v=a[:,i,arms.index(k[0]),:].copy()
            if len(k)==3:
                v-=a[:,i,arms.index(k[-1]),:]
            if i<2:
                v*=-1
            m,s,l,h,n=np.array(r[b]).T
            np.testing.assert_allclose(m,v.mean(0))
            np.testing.assert_allclose(s,v.std(0,ddof=1)/np.sqrt(len(v)))
            np.testing.assert_allclose(m-l,h-m)
            np.testing.assert_array_equal(n,(v<0).sum(0))
    d['rows'][0]['index']+=1
    try:
        stats(d)
    except AssertionError:
        return
    raise AssertionError('duplicated row not detected')


if __name__=='__main__':
    test('pick')
    test('piece')
    print('signed coordinate, SE, contrast and duplicate tests passed')

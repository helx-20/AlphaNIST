import numpy as np
from extension_curve import changes,indices


def test():
    # All trials switch direction between endpoints, with duplicated slots.
    slots=np.tile(np.array([1,1,2,4,4,4]),(5,1))
    a=np.ones_like(slots,dtype=bool)
    b=np.zeros_like(slots,dtype=np.int8)
    raw=changes(dict(start=a,c1=a,m1=b,c2=b,m2=a),slots,2,reps=100)
    assert raw['gap_change2']['macro']==dict(pp=200.,interval=[200.,200.])
    assert raw['gap1']['macro']['pp']==-100.
    rng=np.random.default_rng(5)
    data={'start':a}
    for name in 'cm':
        for i in range(1,7):
            data[name+str(i)]=rng.integers(0,2,slots.shape,dtype=np.int8)
    raw=changes(data,slots,6,reps=200)
    partial={k:data[k] for k in ('start','c1','m1','c6','m6')}
    assert indices('terminal')==(1,6)
    quick=changes(partial,slots,'terminal',reps=200)
    assert quick=={k:v for k,v in raw.items() if k[-1] in '16'}
    assert quick['gap6']==raw['gap6'] and quick['gap_change6']==raw['gap_change6']
    for k in ('c1','m1','c6','m6'):
        try:
            changes({q:v for q,v in partial.items() if q!=k},slots,'terminal',reps=200)
        except AssertionError:
            pass
        else:
            raise AssertionError('missing paired endpoint accepted')
    for j in range(2,7):
        d=data[f'm{j}']-data[f'c{j}']-data['m1']+data['c1']
        z=raw[f'gap_change{j}']
        assert abs(z['macro']['pp']-100*d.mean())<1.e-10
        assert abs(z['rj45']['pp']-100*d[-1].mean())<1.e-10
    assert all(changes(dict(start=a,c1=a,m1=a),slots,1,reps=100)[k]['macro']['pp']==0.
               for k in ('gap1','ordinary1','method1'))


if __name__=='__main__':
    test()
    print('EXTENSION_CURVE_OK')

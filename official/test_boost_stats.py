import numpy as np
from boost_panel import tables,ARMS
from boost_stats import compare


def test():
    rng=np.random.default_rng(81)
    slots=rng.integers(0,12,(5,5,24))
    x=rng.integers(0,6,(2,4,*slots.shape))
    for row in x:
        m=tables(row)
        for j,arm in enumerate(ARMS):
            assert m['counts'][arm][0]==(row[j]==0).sum((0,2)).tolist()
    for k in (1,2):
        z=x[-k:]
        v=compare(z,slots,300)
        assert v['family']==12*k and v['seed']==105790-k and (v['amplified'] is None)==(k==1)
        for key,a in v['items'].items():
            stage,rest=key.split('_',1)
            force=rest.startswith('fewer_force_')
            q=rest.removeprefix('fewer_force_' if force else 'success_')
            y=z if stage=='mean' else z[-1:]
            d=-np.isin(y,[1,2,3]).astype(int) if force else (y==0).astype(int)
            mr,cr,dr,xr=d.transpose(1,0,2,3,4)
            if q=='interaction':
                diff=xr+mr-cr-dr
            else:
                i,j=map(ARMS.index,q.split('_'))
                diff=d[:,i]-d[:,j]
            np.testing.assert_allclose(diff.mean()*100,a['pp'],atol=1e-11)
    print('Two original points, one scaled point and all 36 signed contrasts passed')


if __name__=='__main__':
    test()

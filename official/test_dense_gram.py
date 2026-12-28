import numpy as np
import torch
from dense_gram import project
from dense_meter_stats import summarize,measures,simultaneous


def test_joint():
    g=torch.Generator().manual_seed(124)
    data=torch.randn((27,2,2,3,22),generator=g)
    data+=2.
    data[:,:,:,1]*=.55
    offset=6
    rows=list(project(data,offset))
    for tag in ('full','mean_only'):
        x=data.double().numpy().copy()
        if tag=='mean_only':
            x[...,offset:offset+8]=0.
        for j in range(2):
            v,c=summarize(*[[r[tag][field][j] for r in rows] for field in ('self','other')])
            for i in range(len(data)+1):
                h=np.delete(x[:,j],i-1,axis=0) if i else x[:,j]
                point=np.var(h,axis=0,ddof=1).sum(-1)
                pairs=np.einsum('iawp,jazp->ijawz',h,h)
                ref=pairs[~np.eye(len(h),dtype=bool)].mean(axis=0)
                np.testing.assert_allclose(point,v[i],rtol=1e-12)
                np.testing.assert_allclose(ref,c[i],rtol=1e-12)
            out,absent=measures(v,c)
            assert not absent and len(out)==24
            a=simultaneous(out)
            assert 2.0<a['critical']<4. and a['estimates']['sweep_matched_M']['identified']
            assert a['estimates']['mini_delta_MP']['hi']<0
            c[-1,0,1,0]=0.
            assert set(measures(v,c)[1])=={'sweep_project_M','sweep_matched_M'}
            c[-1,1,0,0]=-1.
            assert len(measures(v,c)[1])==6


if __name__=='__main__':
    test_joint()
    print('DENSE_GRAM_STATS_TEST_OK')

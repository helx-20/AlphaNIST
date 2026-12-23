"""Independent row-wise comparison for the rolling reset exposure diagnostic."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import torch
from rolling_build import build


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('bad ledger accepted')


def run():
    from rolling_yield import rank,scores,aggregate,summary
    from rolling_law import snapshot
    from state_risk import Risk
    from test_online_starts import test
    cells=torch.arange(13,dtype=torch.int32)
    x=torch.randn(len(cells),294)
    def version(t):
        return snapshot(Risk(3).state_dict(),t,cells,x)
    info=version(0)
    info['versions']=[version(i) for i in (512,2560)]
    d=test(method='rolling',band_info=info)[0]['draw_summary']
    bounds,a,extra=rank(cells,d,4096)
    assert bounds==[0,1950,3550,3747]
    out=summary(a[1:].sum(0))
    assert 0<out['uniform']['ess']<=out['actual']['mass']
    end,_,slot,age,outcome,_,_=d['rows'].numpy().T
    born=end-age
    q=d['laws'].numpy()
    j=np.searchsorted(d['boundaries'],born,side='right')-1
    assert extra['excluded_complete']==int(((born>=3747)&(outcome>0)).sum())>0
    # Force both sides of the administrative cutoff even if neither tick
    # happened to contain a sampled reset in this small synthetic ledger.
    edge=d['rows'][np.flatnonzero(j==2)[0]].clone().repeat(2,1)
    edge[:,0]=4096
    edge[:,3]=torch.tensor([350,349])
    edge[:,4]=torch.tensor([2,1])
    _,shift,more=rank(cells,dict(d,rows=torch.cat((d['rows'],edge))),4096)
    np.testing.assert_array_equal(shift[2,0]-a[2,0],[1,350,0,1,1,1])
    assert more['excluded_complete']==extra['excluded_complete']+1
    for i,(lo,hi) in enumerate(zip(bounds,bounds[1:])):
        m=(born>=lo)&(born<hi)
        assert m.sum()==a[i,0,0] and (outcome[m]>0).all()
        w=q[0,slot[m]]/q[j[m],slot[m]]
        t=age[m]
        y=outcome[m]
        np.testing.assert_allclose(a[i,4],[w.sum(),w@t,w[y==3].sum(),w[y==2].sum(),
                                           w@w,np.sum(w[y>=2]**2)],rtol=1.e-12)
        summary(a[i])
    ar=aggregate(np.array([0,0,1]),2,np.array([2,4,6]),np.array([3,2,1]))
    np.testing.assert_array_equal(scores(ar,np.array([2.,.5])),[4.5,15,2,2,8.25,8])
    bad=d['rows'].clone()
    bad[0,5]+=1
    reject(lambda:rank(cells,dict(d,rows=bad),4096))
    bad=d['rows'].clone()
    bad[0,4]=0
    reject(lambda:rank(cells,dict(d,rows=bad),4096))
    reject(lambda:rank(cells,dict(d,boundaries=[0,1950,3551]),4096))
    reject(lambda:rank(cells,dict(d,half=901*32),4096))


if __name__=='__main__':
    torch.manual_seed(612)
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        d=Path(tmp)/'code'
        build(Path(__file__).resolve().parents[1],d,True)
        sys.path.insert(0,str(d))
        run()
    print('ROLLING_YIELD_OK')

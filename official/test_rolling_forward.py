"""Check timestamp cutoffs, inverse proposals and future-only band summaries."""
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
    raise AssertionError('bad temporal split accepted')


def run():
    from rolling_forward import count,measure,summarize
    from online_starts import FIELDS
    c=torch.arange(10)
    p=np.full(10,.1)
    q=np.array([.15,.1,.1,.1,.1,.05,.1,.1,.1,.1])
    def row(t,slot,age,y):
        law=q if 1950<=t<3550 else p
        bits=np.float32(p[slot]/law[slot]).view(np.int32)
        return [t+age,0,slot,age,y,bits,0]
    rows=torch.tensor([row(1949,0,350,2),row(1950,0,12,3),row(3549,5,350,2),
                       row(3550,0,34,1),row(3746,0,350,2),row(3747,0,5,3)])
    d=dict(fields=FIELDS,proposal='rolling',rows=rows,
           laws=torch.tensor(np.stack([p,q,p])),boundaries=[0,1950,3550])
    a=count(c,d,4096,1950,3550)
    b=count(c,d,4096,3550,3747)
    np.testing.assert_allclose(a[0],[2/3,2/3,0,8])
    np.testing.assert_allclose(a[5],[2,0,2,700])
    np.testing.assert_allclose(b.sum(0),[2,0,1,384])
    reject(lambda:count(c,d,4096,3550,3748))
    broken=rows.clone()
    broken[2,5]+=1
    reject(lambda:count(c,dict(d,rows=broken),4096,1950,3550))
    broken[2,4]=0
    reject(lambda:count(c,dict(d,rows=broken),4096,1950,3550))
    groups=np.arange(10)%6
    score=.01*np.arange(10)
    raw=measure(a,groups,score)
    assert np.isclose(raw['top']['1']['coverage'],.25)
    assert np.isclose(raw['brier'],.25+.75*.95**2)
    ok=summarize([(a,[(groups,score)]*2),(b,[(groups,score)]*2)])
    assert len(ok)==2 and ok[0]==ok[1]
    np.testing.assert_allclose(ok[0]['top']['1']['coverage'],(1+2/3)/(1+2+2/3))


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        d=Path(tmp)/'code'
        build(Path(__file__).resolve().parents[1],d,True)
        sys.path.insert(0,str(d))
        run()
    print('ROLLING_FORWARD_OK')

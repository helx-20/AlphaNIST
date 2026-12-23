"""Regress the cutoff boundary, step normalization, ESS and input binding."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import json
import shutil

from late_replay import describe,estimand
from late_summary import check,render


def test():
    t=np.array([1,5,6,350,350,9])
    y=np.array([3,3,3,3,2,1])
    h=np.ones(len(t))
    d=describe(estimand(t,y,h,h))
    assert d['steps']==721 and d['episodes']==6
    assert d['through_five']['raw']==2 and d['later']['raw']==2 and d['timeout']['raw']==1
    assert d['failed']['raw']==d['failed']['weighted']==d['failed']['ess']==5.
    ratio=np.arange(1,7,dtype=float)
    w=1./ratio
    got=describe(estimand(t,y,ratio,w))
    factor=t.sum()/(t@ratio)
    np.testing.assert_allclose(got['through_five']['raw'],factor*3.)
    np.testing.assert_allclose(got['later']['weighted'],factor*2.)
    assert got['failed']['ess']<got['failed']['raw']
    root=Path(__file__).parent
    x,z=check(root)
    assert render(root)==(root/'LATE_CN.md').read_text()
    with TemporaryDirectory() as temp:
        dest=Path(temp)
        for name in ('develop9','develop10','develop12','lateOutcomes53','lateReplay53'):
            shutil.copyfile(root/(name+'.json'),dest/(name+'.json'))
        x['changes']['matrix'][0][1]+=1
        (dest/'lateOutcomes53.json').write_text(json.dumps(x))
        try:
            check(dest)
        except AssertionError:
            pass
        else:
            raise AssertionError('Wrong transition was accepted')
    print('LATE_DIAGNOSTICS_OK')


if __name__=='__main__':
    test()

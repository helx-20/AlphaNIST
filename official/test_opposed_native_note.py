"""Verify the original-noise report and guard against missing controls."""
import io
import contextlib
from copy import deepcopy
from opposed_native import adjust,intervals
from opposed_native_note import *


def fixture():
    rng=np.random.default_rng(3001)
    s=rng.integers(20185,20299,size=(5,24))
    s[4]-=97
    timeout=rng.integers(7,45,size=s.shape)
    p=s.sum(0)/1024.
    x,_=contrast(p)
    draws,_=contrast(rng.normal(p,.035,size=(5000,24)))
    d=adjust(intervals(x,draws,NAMES))
    return dict(**d,order=ORDER,outcomes=RESULTS,counts=np.stack([s,20480-s-timeout,timeout]).tolist(),
                seed=7341,draws=5000,strata=25,checked=11)


def test():
    a=fixture()
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        render(a)
    assert '80,000 |' in buf.getvalue() and 'Bonferroni' in buf.getvalue()
    for i in range(8):
        d=deepcopy(a)
        if i==0:d['checked']=12
        if i==1:d['counts'][0][0][3]+=1
        if i==2:d['items']['plain_mean']['pp']+=.2
        if i==3:d['items']['plain_shift']['joint'][1]+=1.e-5
        if i==4:d['critical']-=.1
        if i==5:d['decisions']['plain']['accelerating']=None
        if i==6:d['registered']=22
        if i==7:d['order']=tuple(reversed(ORDER))
        try:check(d)
        except AssertionError:continue
        raise AssertionError(i)
    print('Original noise trajectory: report, pre-allocated guard and 8 corruptions checked')


if __name__=='__main__':
    test()

"""Detection of rendering and inference errors without using the pending trials."""
from copy import deepcopy
import numpy as np
from probe_note import verify_stats,render,PRIMARY,KEY
from probe_stats import analyze,ORDER,RESULTS


def fixture():
    rng=np.random.default_rng(24576)
    slots=np.broadcast_to(np.arange(4096)%1507,(5,5,4096))
    y=rng.random((5,5,4096,len(ORDER)))
    raw={}
    for i,(level,m,t) in enumerate(ORDER):
        p=.011 if level=='native' else .006
        p+=.00065*(t-76)*int(m=='sprint')
        z=np.choose((y[...,i]<p).astype(int)+(y[...,i]<p*.3).astype(int),[0,1,2])
        raw[level,m,t]={n:z==j for j,n in enumerate(RESULTS)}
    return analyze(raw,slots,5000)


def fails(a,edit):
    b=deepcopy(a)
    edit(b)
    try:
        verify_stats(b)
    except AssertionError:
        return
    raise AssertionError('undetected change')


def test():
    a=fixture()
    c=verify_stats(a).reshape(3,5,2,3,8)
    doc=render(a,c)
    assert doc.count('<details>')==doc.count('</details>')==8
    assert doc.count('前七点合计')==6 and doc.count('八点合计')==6
    assert doc.count('| 80 |')==14
    for name in ('primary','supplement'):
        for col0,value in [('se',10.),('pp',42.),('direction','mistake'),('joint',[-21.,52.])]:
            def tamper(b):
                b[name]['items'][PRIMARY[0]][col0]=value
            fails(a,tamper)
        fails(a,lambda b:b[name].update(critical=1.))
        fails(a,lambda b:b[name]['items'].pop(PRIMARY[0]))
    fails(a,lambda b:b['counts'][0][0].__setitem__(2,-1))
    fails(a,lambda b:b.update(order=ORDER[::-1]))
    fails(a,lambda b:b.update(seed=1))
    fails(a,lambda b:b.update(draws=100))
    print('PROBE_NOTE_OK',len(doc),len(KEY))


if __name__=='__main__':
    test()

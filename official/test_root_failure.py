"""Enumerate both halves and asymmetric horizons rather than assume independent copies."""
from pathlib import Path
from itertools import product
import numpy as np
from root_failure import measure,add,decompose,run,compare,same


def start(w,a,b=None):
    fork=b is not None
    z=a if b is None else (a+b)/2
    # Prefix 3 steps, ordinary path remaining 7, copy remaining 1.
    return dict(roots=1,split=int(fork),raw=a+(b or 0),opposite=int(fork and a!=b),
                both=int(fork and a and b),actual_copy=1 if fork else 0,
                mass=w*z,once=w*w*z,twice=(w*z)**2,
                opposite_w2=w*w*int(fork and a!=b),
                base=7. if fork else 10.,extra=4. if fork else 0.)


def test():
    rows=[start(w,a,b) for w,a,b in product([.25,.75,1.,2.],[0,1],[None,0,1])]
    for cut in range(1,len(rows)):
        v=measure(add(rows))
        p,q=[measure(add(t)) for t in [rows[:cut],rows[cut:]]]
        decompose(v,[p,q])
        y=np.array([r['mass'] for r in rows])
        same(v['variance'],np.var(y)*v['C'])
        same(v['moment'],np.mean(y**2)*v['C'])
        same(v['ess'],y.sum()**2/(y@y))
        same(v['dispersion'],v['C']*np.mean(y>0)*np.var(y[y>0]))
        assert v['steps']==8*10+16*11
    singles=measure(add([start(1.,1),start(1.,0)]))
    paired=measure(add([start(1.,1,1),start(1.,0,0)]))
    assert singles['ess']==paired['ess']==1. and paired['raw']==2
    assert paired['fraction']==1. and paired['dispersion']==0
    assert compare(singles,paired)['difference']<0
    z=measure(start(.5,0,0))
    assert z['ess']==0 and z['fraction'] is None and z['share'] is None
    for bad in [dict(once=5.),dict(both=0),dict(split=0),dict(mass=2.),dict(extra=2.5)]:
        try:measure({**start(1.,1,1),**bad})
        except AssertionError:pass
        else:raise AssertionError('unexpected input accepted')
    d=run(Path(__file__).parent)
    assert [v['total']['fail_roots'] for v in d['arms'].values()]==[969853,944322,671969,684524]
    assert d['arms']['fixedfork']['total']['steps']==2092097161
    print('root outcomes, duplicate failures, unequal durations, zero failures, malformed summaries and four real arms ok')


if __name__=='__main__':
    test()

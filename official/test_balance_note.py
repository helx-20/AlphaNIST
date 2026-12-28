"""Recalculate the tables on deterministic synthetic 4-way repeated measures."""
from balance_stats import summary, CODES
from balance_note import render, verify
from contextlib import redirect_stdout
from io import StringIO
from copy import deepcopy
import numpy as np


def test():
    a=np.random.default_rng(162).normal(size=(96,2,3,4,16))
    m=a.mean(3)
    g=m@m.swapaxes(-1,-2)
    o=m@m.sum(0).swapaxes(-1,-2)-g
    w=np.var(a,axis=3).sum(-1)
    methods=['time','shuffle','balance']
    d=dict(methods=methods,rows=[dict(detail=[dict(fixed_error=1e-6,fixed_within=x) for x in u],
           cards=[dict(projection=dict(gap=[1e-7]),scores={k:[1.,2.] for k in methods})]*2) for u in w[:,0]])
    r=dict(codes=CODES,**summary(g,o,w))
    s=StringIO()
    with redirect_stdout(s):
        render(r,d)
    assert s.getvalue().count('[')>=22 and '整段未通过' in s.getvalue()
    for path in [('passed','sweep'),('passed','mini'),('rows','sweep_BR_bias2','point'),
                 ('pieces','mini','between',0),('pieces','sweep','within',1),
                 ('rows','mini_BR_within','hi'),('rows','sweep_BC_variance','lo')]:
        t=deepcopy(r)
        obj=t
        for k in path[:-1]:
            obj=obj[k]
        if path[0]=='passed':
            obj[path[-1]]=not obj[path[-1]]
        else:
            obj[path[-1]]+=1.
        try:
            verify(t,d)
        except AssertionError:
            continue
        raise AssertionError(path)
    print("All 18 rows and seven corruptions passed")


if __name__=='__main__':
    test()

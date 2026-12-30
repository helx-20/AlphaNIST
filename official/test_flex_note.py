"""Positive and negative checks for the 72-column adaptive report."""
import io,contextlib
import numpy as np
from flex_panel import tables,AGES
from flex_stats import compare
from flex_note import extract,report


def test():
    rng=np.random.default_rng(405)
    slots=rng.integers(0,128,(5,5,4096))
    x=rng.integers(0,6,(2,6,*slots.shape))
    by={a:extract(tables(y)) for a,y in zip(AGES,x,strict=True)}
    res=compare(x,slots,5000)
    out=io.StringIO()
    with contextlib.redirect_stdout(out):
        report(res,by)
    assert out.getvalue().count('(XA−X4)−(A−F)')==2
    for key in ('beats_three',):
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                report(dict(res,**{key:not res[key]}),by)
            except AssertionError:
                continue
            raise AssertionError(key)
    print('All comparison summaries and inverted flags verified with synthetic counts')


if __name__=='__main__':
    test()

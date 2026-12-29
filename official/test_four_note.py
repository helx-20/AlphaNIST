"""Positive and negative checks for the 36-column four-step report."""
import io,contextlib
import numpy as np
from four_panel import tables,AGES
from four_stats import compare
from four_note import extract,report


def test():
    rng=np.random.default_rng(405)
    slots=rng.integers(0,128,(5,5,4096))
    x=rng.integers(0,6,(2,4,*slots.shape))
    by={a:extract(tables(y)) for a,y in zip(AGES,x,strict=True)}
    res=compare(x,slots,5000)
    out=io.StringIO()
    with contextlib.redirect_stdout(out):
        report(res,by)
    assert out.getvalue().count('交互 (')==3
    for key in ('beats_both','superadditive'):
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                report(dict(res,**{key:not res[key]}),by)
            except AssertionError:
                continue
            raise AssertionError(key)
    print('All comparison summaries and inverted flags verified with synthetic counts')


if __name__=='__main__':
    test()

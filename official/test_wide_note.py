from io import StringIO
from contextlib import redirect_stdout
import numpy as np
from wide_stats import analyze,order
from wide_note import render


def test():
    rng=np.random.default_rng(17)
    for cool in (False,True):
        slots=np.broadcast_to(np.repeat(np.arange(16),256),(5,5,4096))
        y=(rng.random((*slots.shape,len(order(cool))))>.99).astype(int)
        d=analyze(y,slots,100,cool)
        out=StringIO()
        with redirect_stdout(out):
            render(d,cool)
        rows=out.getvalue().splitlines()
        assert sum(r.startswith('| ') for r in rows)==(22 if cool else 34)
        assert all(r.count('|') in (4,5,7) for r in rows if r.startswith('|'))
        assert not any('None' in r or 'nan' in r for r in rows)
        print(cool,len(rows))


if __name__=='__main__':
    test()

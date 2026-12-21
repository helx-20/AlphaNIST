"""Check worst-case CV bounds and update traces using small synthetic counts."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from draw_report import summarize, extremes, variation


def test():
    for x in [[2,0,4,2],[1,1,1],[0]]:
        for n in range(6):
            a,b=extremes(x,sum(x)+n)
            options=[np.std(np.add(x,y)) for y in product(range(n+1),repeat=len(x)) if sum(y)==n]
            assert np.isclose(a.std(),min(options)) and np.isclose(b.std(),max(options))
    assert variation(np.arange(3))['cv']==np.std(np.arange(3))
    lines=[f'AUDIT {32*i} {[0,10*i,0,7*i,0]} lr 0.1' for i in range(1,1001)]
    with TemporaryDirectory() as d:
        path=Path(d)/'log'
        def case(kind,draws):
            path.write_text(chr(10).join(lines))
            return summarize(path,dict(windows=[dict(failed=301,failed_terminal_appearances=draws)]*10,
                   all=dict(failed=3010,failed_terminal_appearances=draws*10)),kind)
        assert case('control',1505)['update_bounds']['simultaneous']==10
        trace=[[3,10,2,2.4]]*99+[[4,20,3,4.1]]
        lines.extend(f'RISK_TRACE {3200*i} {trace}' for i in range(1,11))
        for kind in ('split','guided'):
            out=case(kind,1010)
            assert out['unique_terminals']==2010 and out['absent_terminals']==1000
            assert out['repeated_presentations_one_epoch']==10


if __name__=='__main__':
    test()
    print('PASS')

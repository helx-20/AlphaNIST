"""Exercise both report layouts on small generated counts with no evaluation files."""
from contextlib import redirect_stdout
import io
import json
import numpy as np
from nine_stats import N,METHODS,analyze
from nine_note import check,render


def fixture(scaled):
    # Each synthetic trial represents 512 repeats. This only tests arithmetic and rendering.
    ix=np.tile([2,3,5,5,8,8,8,9],(5,5,1))
    n=1 if scaled else 8
    y=np.random.default_rng(596).integers(0,6,size=(*ix.shape,n,9))
    d=analyze(y,ix,scaled,100)
    d['counts']=(np.asarray(d['counts'])*512).tolist()
    d.update(trials=N,slots=37530,draws=5000)
    return json.loads(json.dumps(d))


if __name__=='__main__':
    for scaled in (True,False):
        d=fixture(scaled)
        counts=check(d,scaled)
        with redirect_stdout(io.StringIO()) as f:
            render(d,counts)
        text=f.getvalue()
        assert 'A−CR' in text and 'CR → MR → DR → A' in text and '99.9%' not in text
        assert all('|'+m+'|' in text for m in METHODS)
        assert ('97–100' in text)==(not scaled)
        for k in ('seed','slots','trials','family','critical'):
            broken=dict(d)
            broken[k]+=1
            try:
                check(broken,scaled)
            except AssertionError:
                continue
            raise AssertionError(k)
        d['counts'][0][0][0][2]+=1
        try:
            check(d,scaled)
        except AssertionError:
            continue
        raise AssertionError('counts')
    print('Two reports, paired point checks and 12 invalid inputs OK')

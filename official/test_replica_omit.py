"""Leave out a whole seed pair, a whole table or one task, including ties and reversals."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO

import numpy as np
from replica_note import omit, sensitivity, N, SEED_PAIRS


def test():
    assert N==102400
    rng=np.random.default_rng(321)
    panel=rng.integers(-14,15,size=(4,5,5))
    reports=[]
    for r,batch in enumerate(SEED_PAIRS):
        rows=[dict(net=int(x.sum()),by_bank=x.sum(1).tolist(),by_task=x.sum(0).tolist()) for x in panel[2*r:2*r+2]]
        reports.append(dict(seeds=batch,selected='synthetic',effect=dict(pairs=rows)))
        d=omit(reports)
        for axis,key in enumerate(['seed','bank','task']):
            v=panel[:2*r+2]
            expected=[np.delete(v,i,axis=axis).mean()*100/4096 for i in range(v.shape[axis])]
            np.testing.assert_allclose(expected,d['without_'+key])
        malformed=deepcopy(reports)
        malformed[0]['effect']['pairs'][0]['by_bank'][0]+=1
        try:
            omit(malformed)
        except AssertionError:
            continue
        raise AssertionError('bank mismatch')
    for row in reports:
        for p in row['effect']['pairs']:
            p.update(net=0,by_task=[0]*5,by_bank=[0]*5)
    with redirect_stdout(StringIO()) as buf:
        sensitivity(reports)
    assert '142/143、144/145、146/147、148/149' in buf.getvalue()
    assert '8741、2454000' in buf.getvalue()


if __name__=='__main__':
    test()
    print('PASS group deletion, matched denominators, corruption and ties')

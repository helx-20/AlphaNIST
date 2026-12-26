from copy import deepcopy
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout
import action_ledger_note as l


def corrupt(p,r,tag,path):
    q=deepcopy(p)
    d=q
    for k in path[:-1]:
        d=d[k]
    d[path[-1]]+=1
    try:
        l.inspect(q,r['pairing'][0],r['ranks'][0],tag)
    except AssertionError:
        return
    raise RuntimeError(path)


def test():
    pilot=l.ledger(Path(__file__).parent,74,36)
    data,jobs=pilot
    for tag,run in data.items():
        for path in [('seed',),('noise_steps',),('table',0,0,1),('groups','8','pairs'),
                     ('groups','32','decided_rows'),('groups','16','squared_difference'),
                     ('groups','24','bonus_squared'),('by_task',2,'full_flips'),
                     ('by_task',4,'source_steps'),('groups','24','lived_eight')]:
            corrupt(run['ranks'][0],jobs[tag],tag,path)
    result=l.summarize([pilot])
    assert list(result)==list('ABCD') and [v['total']['pairs'] for v in result.values()]==[8943,8888,8874,8970]
    assert [v['total']['full_flips'] for v in result.values()]==[636,565,603,602]
    assert [v['total']['visible'] for v in result.values()]==[2,3,8,4]
    assert [l.fraction(v['total'],True) for v in result.values()]==['—','—','96.14%','98.43%']
    for k,v in result.items():
        assert v['steps']==36*32*8192 and (v['shared']>0)==(k in 'BD')
    s=StringIO()
    with redirect_stdout(s):
        l.render([pilot],[])
    n=0
    for row in s.getvalue().splitlines():
        if not row.startswith('|'):
            n=0
            continue
        if not n:
            n=row.count('|')
        assert row.count('|')==n,row
    print('Training ledger, first terminations, mismatch tests and rendering passed on four short receipts.')


if __name__=='__main__':
    test()

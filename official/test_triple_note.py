from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from copy import deepcopy
import sys
from triple_note import render,read,compare
from triple_stats import audit,fit
from test_triple_stats import fake


def test(cnt):
    data=fake(cnt)
    p=fit(data[:96])
    r=dict(policy=p,stats=audit(data[96:],p))
    f=StringIO()
    with redirect_stdout(f):
        render(r)
    t=f.getvalue()
    assert '20 项' in t and ('不加第三路。' in t)==(p['choice']['k']==0)
    assert t.count('| 32 |')==2 and 'nan' not in t
    for mutate in [lambda x:x['policy']['choice'].update(s=-.2),
                   lambda x:x['stats']['details']['detail'][0].update(steps=-1),
                   lambda x:x['stats'].update(passed=not x['stats']['passed']),
                   lambda x:x['stats']['values']['ab']['raw'].update(se=8.)]:
        y=deepcopy(r)
        mutate(y)
        try:
            compare(y,r)
        except AssertionError:
            pass
        else:
            raise AssertionError('edited report accepted')


if __name__=='__main__':
    test(.1)
    test(6.)
    if len(sys.argv)>1:
        read(Path(sys.argv[1]))
    print('Third path decisions, reference and display checks passed')

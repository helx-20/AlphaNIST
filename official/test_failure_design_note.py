"""Validate the report against held-out diagnostics, including native probabilities."""
import json
from io import StringIO
from contextlib import redirect_stdout
from test_failure_design import test, write, TemporaryDirectory, Path
from failure_design import RAW, VAL, FIT, review, sha256
from failure_design_note import read, render, NAME, TASKS, fixed


def check(root):
    test(root)
    pins=[sha256((root/n).read_bytes()).hexdigest() for n in (RAW,FIT,VAL)]
    d=review(root,*pins)
    file=root/'failureReview81.json'
    write(file,d)
    out=StringIO()
    with redirect_stdout(out):
        render(*read(root))
    s=out.getvalue()
    assert all(t in s for t in [*NAME.values(),*TASKS])
    assert all(f"{v['value']*100:.2f}%".replace('-','−') in s for v in d['intervals']['rows'].values())
    assert all(fixed(x['equal_fraction']) in s for x in d['arms'].values())
    assert s.count(' | ---:')==13
    for k in ('arms','intervals','same_direction','files'):
        x=json.loads(file.read_bytes())
        if k=='arms':x[k]['slot']['C']+=.1
        if k=='intervals':x[k]['critical']+=1.
        if k=='same_direction':x[k]['joint']=not x[k]['joint']
        if k=='files':x[k][FIT]=pins[2]
        write(file,x)
        try:read(root)
        except AssertionError:pass
        else:raise AssertionError(k)
        write(file,d)
    print('All nine rows, four schemes and five tasks plus four report corruptions checked')


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        check(Path(folder))

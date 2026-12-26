"""No H/GPU input is used. Altering held-out rows, fit provenance or an interval must fail."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile,json
from test_control_note import emit
from fork_affine import run
from fork_affine_note import show,load


def check(p):
    emit(p)
    a=run(p)
    f=p/'controlAffine76.json'
    f.write_text(json.dumps(a,allow_nan=False))
    q=StringIO()
    with redirect_stdout(q):
        show(load(p))
    s=q.getvalue()
    assert 'P1−P0' in s and '18 项' in s and 'Q1−B1' in s
    for i in range(5):
        b=json.loads(json.dumps(a))
        if i==0:b['sources']['formal']='0'*64
        if i==1:b['fit']['coef']['P'][0]+=.01
        if i==2:b['fit']['inputs']='9'*64
        if i==3:b['scores']['values']['Q1-P1']['raw']['joint'][0]+=.00001
        if i==4:b['scores']['passed']=not b['scores']['passed']
        f.write_text(json.dumps(b,allow_nan=False))
        try:load(p)
        except AssertionError:continue
        raise AssertionError(i)
    print('Paired controls, complete recalculation and five mutation checks passed')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:
        check(Path(folder))

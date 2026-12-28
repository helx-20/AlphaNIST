"""Use the sealed 36-update receipts to check the exposure totals and labels."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from dense_exposure_note import ARMS, Path, rows, render, read, validate


def test_reports():
    root=Path(__file__).resolve().parent
    for back in (False,True):
        d=rows(root,back,36)
        out=StringIO()
        with redirect_stdout(out):
            render(d,36)
        s=out.getvalue()
        assert ('| DR |' in s)==back and '3,080' in s and '+1,269' in s
        assert round(d['M']['loss']['slot_ess'])==2726 and round(d['D']['loss']['slot_ess'])==2712
        kind='back' if back else 'base'
        p=read(root/f'exposure97{kind}36.json')
        source={k:read(root/f'{ARMS[k]}GrowplainS80U36.json') for k in p['arms']}
        for path in [('completed',),('safety',),('historical',),('steps',),('restart_unsafe',),
                     ('tasks',4,'distinct'),('loss','slot_ess'),('raw','mass'),('safety_by_age',0),
                     ('history','success_only','completed_distinct'),('history','mixed','loss','new_mass')]:
            m=deepcopy(p)
            x=m['arms'][next(iter(source))]
            for k in path[:-1]:
                x=x[k]
            x[path[-1]]+=1
            try:
                validate(m,back,36,source)
            except AssertionError:
                continue
            raise AssertionError(path)


if __name__=='__main__':
    test_reports()
    print("Both panels and 22 counterexamples passed")

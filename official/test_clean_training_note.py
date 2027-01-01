"""Exercise the reporting checks with existing training-only 8-round pilot receipts."""
from clean_training_note import *
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO


def test_training():
    root=Path(__file__).resolve().parent
    runs=[]
    errors=0
    for i in (1,2,3):
        stem='clean'+FILES[i]+'Pilot'
        z=read(root,'cleanRowsPilot' if i==1 else stem+'Run')
        p=None if i==1 else read(root,stem+'Phase')
        def run(x,y):
            return audit(x,y,i,8,PARENT)
        row=run(z,p)
        assert row['applied'] and row['retained']==(row['used'] if i==1 else 1.)
        runs.append(row)
        def reject(f):
            nonlocal errors
            a,b=deepcopy(z),deepcopy(p)
            f(a,b)
            try:
                run(a,b)
            except (AssertionError, KeyError, TypeError):
                errors+=1
            else:
                raise ValueError('mutation accepted')
        reject(lambda a,b:a.update(parent='0'*64))
        reject(lambda a,b:a['conditional']['overall'].update(norm=0.))
        reject(lambda a,b:a['checkpoint'].update(adam=1680181))
        reject(lambda a,b:a['seeds']['80'].update(mask_hits=1))
        reject(lambda a,b:a['streams']['81'].update(lr_sha='0'*64))
        reject(lambda a,b:a['seeds']['81'].update(failure_draws=0))
        if i>1:
            reject(lambda a,b:b['average']['phase']['prefix'].__setitem__(10,77.))
            reject(lambda a,b:a['twenty']['81'].update(reconstructed_weight=0.))
            reject(lambda a,b:b['points'][0]['ranks'][0].update(rank=81))
            reject(lambda a,b:a['twenty']['81']['failures'].__setitem__(5,41107))
    assert errors==26
    # Only exercises formatting here. The pilot does not include a separate baseline.
    mock=[runs[0]]+runs
    s=StringIO()
    with redirect_stdout(s):
        report((mock,mock))
    assert len([x for x in s.getvalue().splitlines() if x.startswith('|')])==40
    print('validated 3 pilot inputs,',errors,'negative checks, 4 tables')


if __name__=='__main__':
    test_training()

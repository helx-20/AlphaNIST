"""Ensure earlier peaks, nonpositive endpoints and switched selections cannot pass."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import torch

from search_confirm import SCREEN,freeze,keys,locked,plan,digest


def rejects(f):
    try:
        f()
    except (AssertionError,FileExistsError,ValueError):
        return
    raise AssertionError('missing lock or selection check')


def candidates():
    curve=dict(bank=SCREEN,compared=[None]*6,
               models={'tree1':dict(success=20480),'tree6':dict(success=20100),
                       'control6':dict(success=20101)},decision=dict(points=6,status='level'))
    a=dict(ordinary=20200,split=20199,mean=20200)
    report=dict(evaluation=dict(bank=SCREEN,models={k:dict(success=v) for k,v in a.items()}),
                net=dict(split=-1,mean=0),selection_only=True,updates=1000,nomination=None)
    assert plan(report,curve) is None
    curve['models']['tree6']['success']=20110
    assert plan(report,curve)['method']=='repeat'
    curve['decision']['status']='rising'
    assert plan(report,curve) is None
    curve['decision']['status']='level'
    report['evaluation']['models']['mean']['success']=20201
    rejects(lambda:plan(report,curve))
    report.update(net=dict(split=-1,mean=1),nomination='mean')
    assert plan(report,curve)['method']=='mean'
    with TemporaryDirectory() as name:
        root=Path(name)
        s,c=root/'screen.json',root/'curve.json'
        s.write_text(json.dumps(report))
        c.write_text(json.dumps(curve))
        freeze(root,s,c)
        path=root/'search45/wave1/choice.json'
        stamp=digest(path)
        folder,selection,trials=locked(root,stamp)
        assert folder==path.parent and selection==json.loads(path.read_text())
        assert trials['m1'].seeds==(70,71) and trials['c2'].seeds==(72,73)
        assert trials['c2'].arm=='control' and trials['m2'].name=='mean'
        rejects(lambda:freeze(root,s,c))
        path.write_text('{}')
        rejects(lambda:locked(root,stamp))


def state():
    bank=dict(state=torch.zeros(8192,72),cells=torch.arange(8192)%5)
    bank['state'][0]=-0.
    assert len(keys(bank))==5
    bank['state'][0,0]=.1
    assert len(keys(bank))==6
    bank['cells'][0]=5
    assert len(keys(bank))==6
    bank['state'][0,1]=float('nan')
    rejects(lambda:keys(bank))


if __name__=='__main__':
    candidates()
    state()
    print('SEARCH_CONFIRM_OK')

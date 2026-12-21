"""Ensure earlier peaks, nonpositive endpoints and switched selections cannot pass."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import torch

from search_confirm import SCREEN,freeze,keys,locked,plan,digest,history_plan,freeze_history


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


def followup():
    curve=dict(bank=SCREEN,compared=[None]*6,
               models={'tree6':dict(success=20100),'control6':dict(success=20101)},
               decision=dict(points=6,status='level'))
    def make(gain,history):
        net={'history':gain} if history else dict(split=gain,mean=-2)
        pick=next(iter(net)) if gain>0 else None
        a=dict(start=20209,ordinary_default=20199,ordinary=20200,
               **{k:20200+v for k,v in net.items()})
        return dict(evaluation=dict(bank=SCREEN,models={k:dict(success=v) for k,v in a.items()}),
                    net=net,selection_only=True,updates=1000,nomination=pick)
    base,fresh,won=make(0,False),make(10,True),make(1,False)
    assert history_plan(make(-1,True),base,curve,None) is None
    assert history_plan(make(0,True),base,curve,None) is None
    rejects(lambda:history_plan(fresh,won,curve,None))
    prior=dict(plan=plan(won,curve),result=dict(passed=True))
    rejects(lambda:history_plan(fresh,won,curve,prior))
    prior['result']['passed']=False
    assert history_plan(fresh,won,curve,prior)['first_seeds']==[74,76]
    rejects(lambda:history_plan(fresh,base,curve,prior))
    wrong=make(10,True)
    wrong['evaluation']['models']['ordinary']['success']=20201
    rejects(lambda:history_plan(wrong,base,curve,None))
    with TemporaryDirectory() as name:
        root=Path(name)
        h,s,c=root/'followup.json',root/'screen.json',root/'curve.json'
        for path,obj in [(h,fresh),(s,base),(c,curve)]:
            path.write_text(json.dumps(obj))
        freeze_history(root,h,s,c)
        stamp=digest(root/'search45/wave2/choice.json')
        folder,choice,ts=locked(root,stamp,2)
        assert choice['evaluation_seeds']==[2452000,2452100,2452200,2452300]
        assert ts['m1'].name=='history' and ts['m1'].control==ts['c1']
        assert ts['c2'].seeds==(76,77) and ts['m2'].folder(root)!=ts['c2'].folder(root)
        assert ts['m2'].reference(root)==ts['c2'].folder(root)
        rejects(lambda:freeze_history(root,h,s,c))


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
    followup()
    state()
    print('SEARCH_CONFIRM_OK')

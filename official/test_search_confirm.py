"""Ensure earlier peaks, nonpositive endpoints and switched selections cannot pass."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from copy import deepcopy
import torch

from search_confirm import SCREEN,freeze,keys,locked,plan,digest,history_plan,freeze_history,distinct


def rejects(f):
    try:
        f()
    except (AssertionError,FileExistsError,ValueError):
        return
    raise AssertionError('missing lock or selection check')


def stamped(report,curve):
    short=report['evaluation']['models']
    for name in ['start',*(f'{arm}{i}' for i in range(1,7) for arm in ('tree','control'))]:
        curve['models'].setdefault(name,dict(success=20100)).update(record='a'*64)
    for a,b in [('start','start'),('ordinary_default','control1')]:
        curve['models'][b]['success']=short.setdefault(a,dict(success=20100))['success']
    for row in short.values():
        row['record']='a'*64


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
        stamped(report,curve)
        s.write_text(json.dumps(report))
        for arm in ('start','tree1','control6'):
            old=deepcopy(curve)
            del old['models'][arm]['record']
            c.write_text(json.dumps(old))
            rejects(lambda:freeze(root,s,c))
            assert not (root/'search45').exists()
        c.write_text(json.dumps(curve))
        for arm,bad in [('mean',None),('split','q'*64),('start','b'*64),('ordinary_default','c'*64)]:
            changed=deepcopy(report)
            changed['evaluation']['models'][arm]['record']=bad
            s.write_text(json.dumps(changed))
            rejects(lambda:freeze(root,s,c))
            assert not (root/'search45').exists()
        s.write_text(json.dumps(report))
        freeze(root,s,c)
        path=root/'search45/wave1/choice.json'
        stamp=digest(path)
        folder,selection,trials=locked(root,stamp)
        assert folder==path.parent and selection==json.loads(path.read_text())
        assert trials['m1'].seeds==(70,71) and trials['c2'].seeds==(72,73)
        assert trials['c2'].arm=='control' and trials['m2'].name=='mean'
        rejects(lambda:freeze(root,s,c))
        c.write_text('{}')
        assert locked(root,stamp)[1]['curve']==digest(path.parent/'curve.json')
        (path.parent/'curve.json').write_text('{}')
        rejects(lambda:locked(root,stamp))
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
    # First choice was frozen while the 6k trajectory was still rising.
    early=deepcopy(curve)
    early['decision']['status']='rising'
    for name in ['start',*[f'{arm}{i}' for arm in ('tree','control') for i in range(1,7)]]:
        z=early['models'].setdefault(name,dict(success=20100))
        z.update(record='a'*64,telemetry={'sha':'b'*64},key=name,steps=1,by_task=[4020]*5,safety=[],timeout=[])
    late=deepcopy(early)
    late.update(decision=dict(status='level',points=8),compared=[None]*8)
    late['models'].update(tree8=dict(success=20102),control8=dict(success=20100))
    assert history_plan(fresh,won,late,prior,early)['method']=='history'
    late['models']['tree2']['record']='c'*64
    rejects(lambda:history_plan(fresh,won,late,prior,early))
    late['models']['tree2']['record']='a'*64
    late['models']['control6']['telemetry']['sha']='d'*64
    rejects(lambda:history_plan(fresh,won,late,prior,early))
    wrong=make(10,True)
    wrong['evaluation']['models']['ordinary']['success']=20201
    rejects(lambda:history_plan(wrong,base,curve,None))
    with TemporaryDirectory() as name:
        root=Path(name)
        h,s,c=root/'followup.json',root/'screen.json',root/'curve.json'
        stamped(base,curve)
        stamped(fresh,curve)
        for path,obj in [(h,fresh),(s,base),(c,curve)]:
            path.write_text(json.dumps(obj))
        bad=deepcopy(fresh)
        del bad['evaluation']['models']['history']['record']
        h.write_text(json.dumps(bad))
        rejects(lambda:freeze_history(root,h,s,c))
        assert not (root/'search45').exists()
        h.write_text(json.dumps(fresh))
        for arm in ('split','mean'):
            old=deepcopy(base)
            row=old['evaluation']['models'][arm]
            if arm=='split':
                del row['record']
            else:
                row['record']='q'*64
            s.write_text(json.dumps(old))
            rejects(lambda:freeze_history(root,h,s,c))
            assert not (root/'search45').exists()
        s.write_text(json.dumps(base))
        freeze_history(root,h,s,c)
        stamp=digest(root/'search45/wave2/choice.json')
        folder,choice,ts=locked(root,stamp,2)
        assert choice['evaluation_seeds']==[2452000,2452100,2452200,2452300]
        assert ts['m1'].name=='history' and ts['m1'].control==ts['c1']
        assert ts['c2'].seeds==(76,77) and ts['m2'].folder(root)!=ts['c2'].folder(root)
        assert ts['m2'].reference(root)==ts['c2'].folder(root)
        rejects(lambda:freeze_history(root,h,s,c))
        assert digest(s)==digest(folder/'original_screen.json')==choice['original_screen']
        (folder/'original_screen.json').write_text('{}')
        rejects(lambda:locked(root,stamp,2))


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
    with TemporaryDirectory() as folder:
        def table(n):
            data=torch.zeros(8192,72)
            data[:,0]=torch.arange(8192)+n*8192
            dest=Path(folder)/str(n)
            torch.save(dict(info={},state=data,cells=torch.arange(8192)%35),dest)
            return dest
        a,b,c,d=[table(i) for i in range(4)]
        out=distinct({},[a],[b,c],[d])
        assert out['new_training_states']==16384 and out['new_states']==8192
        rejects(lambda:distinct({},[a],[a,c],[d]))
        rejects(lambda:distinct({},[a],[b,b],[d]))
        rejects(lambda:distinct({},[a],[b,c],[b]))
        rejects(lambda:distinct({},[a],[b,c],[d,d]))
        # A single slot reappears with a different start tag and the same task.
        data=torch.load(d,weights_only=True)
        data['cells'][0]=10
        data['state'][0,0]=-0.
        torch.save(data,d)
        rejects(lambda:distinct({},[a],[b,d],[c]))
        rejects(lambda:distinct({},[a],[b,c],[d]))


def pilots():
    from search_confirm import retired_pilots
    from prior_tables import PREVIOUS,require,additional
    require(PREVIOUS)
    rejects(lambda:require(PREVIOUS[1:]))
    rejects(lambda:require(PREVIOUS[:-1]+PREVIOUS[:1]))
    rejects(lambda:require(PREVIOUS[::-1]))
    with TemporaryDirectory() as d:
        p=Path(d)
        assert additional(p/'unused',[]) is None
        (p/'choice.json').write_text('{}')
        files=[p/str(i) for i in range(8)]
        for i,f in enumerate(files):
            f.write_text(str(i))
        extra=additional(p,files)
        rejects(lambda:additional(p,files[:-1]))
        rejects(lambda:additional(p,[files[0]]*8))
        files[2].write_text('changed')
        assert extra!=additional(p,files)
    with TemporaryDirectory() as folder:
        root=Path(folder)
        def catalogs(base,tag):
            q=base/'target20/search/SearchOrdinaryS970U36'
            q.mkdir(parents=True)
            pair=[q/f'catalog-{k}.pt' for k in (970,971)]
            for f in pair:
                f.write_text(tag+f.name)
            return pair
        a=catalogs(root/'retired/node1','one')
        b=catalogs(root,'two')
        expected=[tuple(digest(p) for p in group) for group in (a,b)]
        assert retired_pilots(root,expected)==a+b
        b[1].write_bytes(a[1].read_bytes())
        rejects(lambda:retired_pilots(root,expected))
        b[0].write_bytes(a[0].read_bytes())
        rejects(lambda:retired_pilots(root,expected))
        a[1].unlink()
        rejects(lambda:retired_pilots(root,expected))


if __name__=='__main__':
    pilots()
    candidates()
    followup()
    state()
    print('SEARCH_CONFIRM_OK')

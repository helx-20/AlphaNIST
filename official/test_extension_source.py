"""Check catalog provenance, separate rolling seeds and arm-specific checkpoints."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import chdir
import json

import torch

from extension_source import selected,optimizer,parent
from joint_compare import verified
from search_confirm import SCREEN,freeze
from search_trial import Trial
from search_training import traces
from state_risk import digest
from test_search_confirm import stamped


def rejected(f):
    try:
        f()
    except (FileNotFoundError,ValueError,KeyError,AssertionError):
        return
    raise AssertionError('accepted wrong stage')


def source():
    curve=dict(bank=SCREEN,compared=[None]*6,decision=dict(points=6,status='level'),models={})
    marks=dict(ordinary=20000,mean=20002,split=20001)
    screen=dict(updates=1000,selection_only=True,nomination='mean',net=dict(split=1,mean=2),
                evaluation=dict(bank=SCREEN,models={k:dict(success=n) for k,n in marks.items()}))
    stamped(screen,curve)
    with TemporaryDirectory() as tmp, chdir(tmp):
        base=Path(tmp)
        root=base/'target20'
        src=root/'runA'
        src.mkdir(parents=True)
        s,c=base/'s.json',base/'c.json'
        s.write_text(json.dumps(screen))
        c.write_text(json.dumps(curve))
        freeze(base,s,c)
        choice=base/'search45/wave1/choice.json'
        stamp=digest(choice)
        assert selected(root,stamp)==screen
        rejected(lambda:selected(root,'a'*64))
        for args in [('ordinary',66,5000),('split',68,36),('history',68,5000),('mean',974,5000)]:
            rejected(lambda:Trial(*args,offset=1000))
        t=Trial('mean',68,5000,1000)
        rejected(lambda:parent(root,Trial('split',68,5000,1000),stamp))
        assert t.catalogs==(66,67) and t.seeds==(68,69) and t.control.offset==1000
        assert t.control.stem=='ExtendOrdinaryS68U5000' and t.control.folder(root)!=t.folder(root)
        rejected(lambda:t.prepare(root))
        for origin in t.catalogs:
            p=src/f'catalog-{origin}.pt'
            torch.save(dict(seed=origin),p)
            torch.save(dict(bank=digest(p)),src/f'control-{origin}.pt')
        for arm in (t.control,t):
            folder=arm.prepare(root)
            arm.check(root)
            assert digest(folder/'catalog-67.pt')==digest(src/'catalog-67.pt')
            assert not (folder/'catalog-69.pt').exists()
            (folder/'catalog-66.pt').unlink()
            rejected(lambda:arm.check(root))
        log=base/'stage.log'
        log.write_text('VERIFIED model_55000.pt 32000 32315\n')
        assert verified(log,55000,offset=1000).name=='model_55000.pt'
        rejected(lambda:verified(log,55000))
        rejected(lambda:verified(log,54000,offset=1000))
        sm=Trial('mean',974,36,1000)
        lines=[f'SEARCH_START {sm.stem} {j} 0.0 36' for j in sm.seeds]
        lines.extend(f'SEARCH_TRACE {j} 36 {[4096*32*36,99,88,128,.1]}' for j in sm.seeds)
        data,points=traces(sm,lines)
        assert points==[36] and data[975][36][2]==88


def states():
    values={k:dict(step=torch.tensor(1080020),exp_avg=torch.ones(2),
                   exp_avg_sq=torch.ones(2)) for k in range(45)}
    d=dict(optimizer_state_dict=dict(param_groups=[dict(params=list(values),lr=1.e-5)],state=values))
    assert optimizer(d)==1.e-5
    values[5]['exp_avg_sq'][0]=-1
    rejected(lambda:optimizer(d))
    values[5]['exp_avg_sq'][0]=1
    values[3]['step']-=1
    rejected(lambda:optimizer(d))
    values[3]['step']+=1
    del values[0]
    rejected(lambda:optimizer(d))


if __name__=='__main__':
    source()
    states()
    print('EXTENSION_SOURCE_OK')

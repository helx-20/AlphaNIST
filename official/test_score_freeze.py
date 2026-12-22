"""Reject mismatched controls, nonpositive scores and altered data across waves."""
from pathlib import Path
from copy import deepcopy
from tempfile import TemporaryDirectory
import json
import torch

from search_confirm import (freeze_history,score_gain,locked,digest,distinct,
                            SCREEN,START,Trial,SAFETY)
from score_split import scales,SWEEP
from test_search_confirm import rejects,stamped


def fixture(gain):
    marks=dict(start=20209,ordinary_default=20199,ordinary=20200,mean=20200,split=20199)
    def training(name,sha):
        trial=Trial(name,66,1000)
        return dict(start=START,updates=1000,initial_lr=.00003,entropy=0.,solver_faults=0,
                    arm=trial.arm,name=name,stem=trial.stem,model=dict(sha=sha),total=dict(steps=262144000),
                    ranks=[dict(seed=s,bank=str(s),material='m',initial='i') for s in trial.seeds])
    models={k:dict(success=v,sha=k[0]*64) for k,v in marks.items()}
    curve=dict(bank=SCREEN,compared=[None]*6,models={},decision=dict(points=6,status='level'))
    base=dict(net=dict(split=-1,mean=0),updates=1000,selection_only=True,nomination=None,
              evaluation=dict(bank=SCREEN,models=models),training=dict(ordinary=training('ordinary','o'*64)))
    stamped(base,curve)
    new=deepcopy(base)
    new.update(nomination='score' if gain>0 else None,net=dict(score=gain))
    m=new['evaluation']['models']
    del m['mean'],m['split']
    m['score']=dict(success=20200+gain,sha='c'*64,record='b'*64)
    t=training('score','c'*64)
    t.update(path_limit=32,period=1,scale_sha=SWEEP,score_scales=scales())
    new['training']['score']=t
    return base,new,curve


def run():
    from search_confirm import prior_score
    with TemporaryDirectory() as temp:
        root=Path(temp)
        src,update,old=[root/(k+'.json') for k in ('base','new','old')]
        for gain in (-5,0,5):
            base,new,curve=fixture(gain)
            assert score_gain(new,base)==gain
            for p,v in zip((src,update,old),(base,new,curve),strict=True):
                p.write_text(json.dumps(v))
            if gain<=0:
                assert prior_score(root,base,update) is None
                rejects(lambda:freeze_history(root,update,src,old,scored=True))
                assert not (root/'search45').exists()
        rejects(lambda:prior_score(root,base,update))
        rejects(lambda:prior_score(root,base,root/'missing.json'))
        for key,value in [('scale_sha','b'*64),('score_scales',[.1]*5),('path_limit',16),
                          ('period',8),('stem','SearchMeanS66U1000'),('initial_lr',1e-5)]:
            other=deepcopy(new)
            other['training']['score'][key]=value
            rejects(lambda:score_gain(other,base))
        other=deepcopy(new)
        other['training']['ordinary']['model']['sha']='k'*64
        rejects(lambda:score_gain(other,base))
        freeze_history(root,update,src,old,scored=True)
        lock=root/'search45/wave3/choice.json'
        stamp=digest(lock)
        folder,p,trials=locked(root,stamp,3)
        assert p['evaluation_seeds']==[2453000,2453100,2453200,2453300]
        assert p['classifier']==SAFETY and p['net']==5
        assert trials['c1'].seeds==(78,79) and trials['m2'].seeds==(80,81)
        assert trials['m1'].control==trials['c1']
        assert trials['m2'].reference(root)==trials['c2'].folder(root)
        rejects(lambda:freeze_history(root,update,src,old,scored=True))
        for s in p['evaluation_seeds']:
            path=folder/str(s)
            path.mkdir()
            (path/'bank.pt').write_text(str(s))
        for k in ('c1','c2'):
            t=trials[k]
            path=t.folder(root/'target20')
            path.mkdir(parents=True)
            for s in t.seeds:
                (path/f'catalog-{s}.pt').write_text(str(s))
        stamps=prior_score(root,base,update)
        assert stamps['lock']==stamp and len(stamps['tables'])==8
        update.write_text(json.dumps(fixture(-1)[1]))
        rejects(lambda:prior_score(root,base,update))
        p['net']=10
        lock.write_text(json.dumps(p))
        rejects(lambda:locked(root,digest(lock),3))
        # Include all diagnostic panel banks in the later-wave comparison.
        pth=folder/'panel.pt'
        bank=dict(info={},cells=torch.arange(8192)%5,state=torch.zeros(8192,72))
        bank['state'][:,0]=torch.arange(8192)
        torch.save(dict(bank=bank),pth)
        torch.save(bank,folder/'b.pt')
        rejects(lambda:distinct({},[pth],[folder/'b.pt'],[]))
    print('SCORE_FREEZE_OK')


if __name__=='__main__':
    run()

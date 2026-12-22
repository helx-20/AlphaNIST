"""CPU checks for the screen, fresh seed pairs and telemetry accounting."""
from pathlib import Path
import tempfile
from contextlib import chdir
import torch
from search_trial import Trial
from search_training import traces,pair
from state_risk import digest


def rejected(fn):
    try:
        fn()
    except (AssertionError,FileNotFoundError,ValueError,KeyError):
        return
    raise AssertionError('accepted invalid plan or audit')


def plans():
    rejected(lambda:Trial('mean',67,1000))
    rejected(lambda:Trial('split',68,1000))
    rejected(lambda:Trial('mean',70,6000))
    rejected(lambda:Trial('ordinary',966,1000))
    rejected(lambda:Trial('repeat',70,1000))
    rejected(lambda:Trial('unknown',66,1000))
    rejected(lambda:Trial('score',66,6000))
    rejected(lambda:Trial('score',68,5000,1000))
    assert Trial('score',966,36).control==Trial('ordinary',966,36)
    for seed in (66,78,80):
        trial=Trial('score',seed,1000)
        assert trial.arm=='tree' and trial.entropy==0. and trial.control==Trial('ordinary',seed,1000)
    rejected(lambda:Trial('history',66,128))
    rejected(lambda:Trial('history',966,36))
    rejected(lambda:Trial('ordinary',966,128))
    assert Trial('history',966,128).arm=='control'
    assert Trial('history',74,1000).control==Trial('ordinary',74,1000)
    assert Trial('history',66,1000).reference(Path('root'))==Path('root/runA')
    assert Trial('reference',70,6000).entropy==.006
    assert Trial('repeat',72,6000).control.seeds==(72,73)
    with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
        root=Path(tmp)
        t=Trial('mean',72,1000)
        assert t.control.entropy==t.entropy==0
        rejected(lambda:t.prepare(root))
        folder=t.control.prepare(root)
        t.control.check(root)
        assert not list(folder.iterdir())
        for s in t.seeds:
            path=folder/f'catalog-{s}.pt'
            torch.save(dict(seed=s),path)
            torch.save(dict(bank=digest(path)),folder/f'control-{s}.pt')
        rejected(lambda:t.control.check(root))
        dest=t.prepare(root)
        t.check(root)
        assert dest!=folder
        rejected(lambda:t.prepare(root))
        assert digest(dest/'catalog-72.pt')==digest(folder/'catalog-72.pt')
        (dest/'catalog-72.pt').write_bytes(b'bad')
        rejected(lambda:t.check(root))


def audit():
    t=Trial('mean',70,1000)
    lines=[]
    for s in t.seeds:
        lines.append(f'SEARCH_START {t.stem} {s} 0.0 1000')
        for u in range(200,1001,200):
            lines.append(f'SEARCH_TRACE {s} {u} {[131072*u,u,2*u,4*u,u*.25]}')
    raw,points=traces(t,lines)
    assert raw[71][600][3]==2400 and len(points)==5
    rejected(lambda:traces(t,lines[:-1]))
    rejected(lambda:traces(t,lines+[lines[1]]))
    rejected(lambda:traces(t,[s.replace(' 0.0 1000',' 0.006 1000') for s in lines]))
    rejected(lambda:traces(t,lines[:-1]+[lines[-1].replace('4000,','7000,')]))
    scored=Trial('score',70,1000)
    lines=[s.replace(t.stem,scored.stem) for s in lines]
    traces(scored,lines[:-1]+[lines[-1].replace('4000,','14000,')])
    rejected(lambda:traces(scored,lines[:-1]+[lines[-1].replace('4000,','14001,')]))
    d=dict(arm='control',start='s',updates=1000,initial_lr=.00003,entropy=0.,solver_faults=0,
           total=dict(steps=262144000),model=dict(sha='c'),
           ranks=[dict(seed=s,bank=str(s),material='m',initial='i') for s in t.seeds])
    e=dict(d,arm='tree',model=dict(sha='t'))
    pair(d,e)
    h=dict(e,arm='control',name='history',ranks=[dict(r,history=[0,1]) for r in e['ranks']])
    pair(dict(d,name='ordinary'),h)
    rejected(lambda:pair(dict(d,name='history'),h))
    rejected(lambda:pair(dict(d,name='ordinary'),dict(h,ranks=d['ranks'])))
    rejected(lambda:pair(d,dict(e,entropy=.006)))
    rejected(lambda:pair(d,dict(e,model=d['model'])))
    rejected(lambda:pair(d,dict(e,ranks=d['ranks'][::-1])))


if __name__=='__main__':
    plans()
    audit()
    print('SEARCH_TRIAL_OK')

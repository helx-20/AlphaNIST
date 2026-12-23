"""Check ineligible arms, screening ties and stale or altered locks."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from replica_choice import CONTROL, METHODS, OFFICIAL, ORDER, PINS, SEEDS, SEED_PAIRS
from replica_choice import STAMP, TASKS, authorize, check, rank


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('invalid lock accepted')


def test():
    x={m:100800 for m in reversed(METHODS)}
    x['adaptive']=100834
    x[CONTROL]=101000
    assert rank(x)==ORDER[0]
    x['flowtree']+=1
    assert rank(x)=='flowtree'
    reject(lambda:rank(dict(x,routed=102400)))
    reject(lambda:rank({k:v for k,v in x.items() if k!=CONTROL}))
    h=lambda k:sha256(k.encode()).hexdigest()
    models={k:dict(by_task=[20200]*4+[v-80800],sha=h(k),log=h('log'+k)) for k,v in x.items()}
    data=dict(order=list(ORDER),selected='flowtree',control=CONTROL,source=h('s'),endpoint=59000,
              parent=OFFICIAL,manifest=STAMP,tasks=list(TASKS),tables=list(SEEDS),official54=100823,
              official59=100834,models=models,scores=x,screening=[66,67],pins=PINS,margin=-199,
              replications=[list(v) for v in SEED_PAIRS],selected_family='refresh')
    assert check(data)=='flowtree'
    for key,value in (('endpoint',58000),('order',list(reversed(ORDER))),('selected',CONTROL),
                      ('margin',1),('control','adaptive'),('replications',[[66,142],[146,148]])):
        reject(lambda:check(dict(data,**{key:value})))
    corrupt=deepcopy(data)
    corrupt['models']['flowtree']['by_task'][0]-=1
    reject(lambda:check(corrupt))
    with TemporaryDirectory() as folder:
        path=Path(folder)/'lock.json'
        path.write_text(json.dumps(data))
        proof=sha256(path.read_bytes()).hexdigest()
        assert authorize(path,proof,'flatplain',142,5000)=='history'
        assert authorize(path,proof,'flowtree',144,5000)=='refresh'
        assert authorize(path,proof,'flowtree',180,36)=='refresh'
        for key,s,n in [('flatplain',66,5000),('flowtree',142,36),('histtree',142,5000),
                        ('adaptive',144,5000),('flowtree',148,1000)]:
            reject(lambda:authorize(path,proof,key,s,n))
        first=path.with_name('replicaRound1.json')
        for s in (146,148):
            reject(lambda:authorize(path,proof,'flowtree',s,5000))
            reject(lambda:authorize(path,proof,'flatplain',s,5000,h('absent')))
            for passed,who,token in [(False,'flowtree',proof),(True,'histtree',proof),
                                     (True,'flowtree',h('stale')),(True,'flowtree',proof)]:
                first.write_text(json.dumps(dict(round=1,choice=token,selected=who,control=CONTROL,
                                                 passed=passed,proof=h('missing lane evidence'))))
                receipt=sha256(first.read_bytes()).hexdigest()
                reject(lambda:authorize(path,proof,'flowtree',s,5000,receipt))
                reject(lambda:authorize(path,proof,'flatplain',s,5000,h('stale report')))
        path.write_text(json.dumps(data)+'\n')
        reject(lambda:authorize(path,proof,'flatplain',142,5000))


if __name__=='__main__':
    test()
    print('single-policy lock and disjoint seed plan checked')

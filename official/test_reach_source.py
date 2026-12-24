import json
from pathlib import Path
from reach_source import key,parse,release,TRAIN,BANK,ARMS,device


def fail(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError(args)


def test():
    names=set()
    for k in (68,72,96,100):
        for m in ARMS:
            for a in range(k+1,k+6):
                x=key(k,m,a)
                assert parse(x)==(k,m,a) and x not in names
                assert device(x,8741)==int(m!='plain')
                names.add(x)
    for label in ('r73plain68','r73plain74','r72plain69','r73tree069','x73plain69','r73span73'):
        fail(parse,label)
    p=json.loads(Path(__file__).with_name('reachgrowplain68.json').read_bytes())
    for a in range(69,74):
        age=a*1000
        delta=age-68000
        item=dict(stem='SearchGrowplainS72U5000',method='growplain',age=age,code=TRAIN,bank=BANK,
                  parent=p['actor'],ticks=delta*32,solver_faults=0,arm='control',
                  entropy_on=min(4000,delta),entropy_off=max(0,delta-4000),model=dict(sha='x'),
                  changes=[dict(at=t) for t in [64000,128000] if t<=delta*32],
                  first=[],initial=[],pilot='x',log='y',lr=.006,training=[])
        assert release(68,'plain',a,p,item)['age']==age
        for bad in (dict(solver_faults=1),dict(code='X'),dict(parent=p['previous']),
                    dict(stem='SearchGrowplainS70U5000'),dict(ticks=0),dict(entropy_off=88),
                    dict(changes=item['changes']+[dict(at=128000)])):
            fail(release,68,'plain',a,p,item|bad)
    print('60 labels, boundary ages, source, update and entropy checks passed')


if __name__=='__main__':
    test()

"""Reject the wrong history, age, enrollment decision, or training-state hash."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from twin_build import gate
from twin_parent import validate,PREVIOUS,ARMS,INITIAL,BANK


def rejects(call,*args):
    try:
        call(*args)
    except (AssertionError,KeyError):
        return
    raise AssertionError('invalid input accepted')


def test_gate():
    with TemporaryDirectory() as temp:
        root=Path(temp)
        files={f'returnPoint{i}.json':str(i).encode() for i in range(85,89)}
        for k,b in files.items():
            (root/k).write_bytes(b)
        r=dict(inputs={k:sha256(b).hexdigest() for k,b in files.items()},family=25,seed=97848,
               trials=102400,slots=37530,items={str(i):None for i in range(23)})
        for key in ('MR_P_mean','MR_M_mean'):
            r['items'][key]=dict(direction='positive',joint=[.01,.13],pp=.07)
        path=root/'returnFull88.json'
        for key in ('MR_M_mean','MR_P_mean'):
            z=r['items'][key]
            z['joint'][0]=0
            path.write_text(json.dumps(r))
            rejects(gate,root)
            z['joint'][0]=.01
        path.write_text(json.dumps(r))
        assert gate(root)==sha256(path.read_bytes()).hexdigest()
        (root/'returnPoint85.json').write_text('86')
        rejects(gate,root)


def parents():
    assert set(ARMS.values())=={(a,b) for a in PREVIOUS for b in (False,True)}
    for tag,(code,actor,audit,pilot) in PREVIOUS.items():
        e=dict(dataset=tag,source='growplain',code=code,actor=actor,audit=audit,pilot=pilot,
               job=tag.capitalize()+'GrowplainS80U4000',seeds=[80,81],age=88000,bank=BANK,previous=INITIAL,
               at=128000,steps=1760020,count=17563779072,entropy_on=4000,entropy_off=0,
               records=['7'*64,'8'*64],lr=2.e-5)
        for k in ('prefix','risk','model','scores','table','ratio'):
            e[k]='5'*64
        assert validate(e)['first']==82
        for key,v in e.items():
            bad='notvalid' if type(v) is str else [] if type(v) is list else -1
            rejects(validate,dict(e,**{key:bad}))
        other,=[p for p in PREVIOUS if p!=tag]
        rejects(validate,dict(e,dataset=other))
        rejects(validate,dict(e,actor=PREVIOUS[other][1]))
        rejects(validate,dict(e,records=['9'*64]*2))


if __name__=='__main__':
    parents()
    test_gate()
    print('88k parent and positive-lower-bound checks passed')

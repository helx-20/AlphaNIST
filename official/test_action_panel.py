"""Validate checkpoint identities on real control logs with four synthetic new models."""
from copy import deepcopy
import json
from action_panel import ARMS,AGES,REF,NEW,PRIOR,HERE,label,validate,verify,LOCK
import action_source as src



def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('invalid input accepted')


def test():
    old=json.loads((HERE/PRIOR).read_bytes())
    verify(old)
    prev=None
    for a in AGES:
        train={label(m,a):deepcopy(old['training'][label(m,a)]) for m in REF}
        assert LOCK==src.digest(HERE/'ACTION_TRAIN_CN.md')
        for j,m in enumerate(NEW):
            n=label(m,a)
            assert src.parse(n)==(72 if a<=76 else 76,m,a)
            reject(src.parse,n.replace('n76','n80') if a<=76 else n.replace('n80','n76'))
            train[n]=dict(deepcopy(train[label('sprint',a)]),sha=str(j+1)*64)
            if a>76:
                train[n].update(parent=str(j+1)*64,receipt=str(j+2)*64,sha=str(j+5)*64)
        validate(a,train,prev)
        for j,m in enumerate(NEW):
            n=label(m,a)
            other=train[label(NEW[(j+1)%len(NEW)],a)]
            for k,v in [('age',0),('gate',''),('fit',''),('limit',39),('center',''),('parent',''),
                        ('first',[]),('receipt',other['receipt'] if a>76 else ''),
                        ('sha',other['sha']),('entropy_off',1),('changes',[dict(at=0)]),('rule','')]:
                reject(validate,a,{**train,n:dict(train[n],**{k:v})},prev)
        if a==76:
            prev={'totals':{k:{'sha':v['sha']} for k,v in train.items()}}
    print('ACTION_PANEL all 8 ages, 4 new lineages, 416 corruptions rejected')


if __name__=='__main__':
    test()

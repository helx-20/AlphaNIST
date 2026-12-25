"""Prior real controls and synthetic new rows. Do not simulate a gate record on disk."""
from copy import deepcopy
from pathlib import Path
import json
from sprint_gate import choice
from sprint_panel import validate,AGES,ARMS,points,label,reference,origin,PRIOR,digest


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise RuntimeError('invalid input was accepted')


for m,a in points(AGES):
    k=72 if a<=76 else 76
    assert origin(m,a).parse(label(m,a))==(k,m,a)
assert len(points(AGES))==32
reject(points,(75,76))
reject(label,'head',80)
reject(label,'plain',72)
reject(label,'sprint',81)
reject(label,'plain',True)
reject(label,'growtree',76)


def training():
    gate='4'*64
    cfg=choice('new8',16)
    tr={}
    for m,a in points(AGES):
        if m=='sprint':
            row=deepcopy(tr[label('price',a)])
            row.update(sha=str(92000+a).zfill(64),fit=cfg['scorer'],gate=gate,limit=cfg['limit'])
            if a>76:
                row.update(parent=tr[label('sprint',76)]['sha'],receipt='7'*64)
        else:
            row=json.loads(reference(m,a).read_bytes())['training'][label(m,a)]
        tr[label(m,a)]=row
    return tr,cfg,gate,{m:tr[label(m,76)]['sha'] for m in ARMS}


def real_controls():
    assert digest(Path('sprintPrecision76.json'))==PRIOR
    train,cfg,gate,parents=training()
    validate(train,AGES,cfg,gate,parents)
    for a in AGES:
        one={label(m,a):train[label(m,a)] for m in ARMS}
        validate(one,(a,),cfg,gate,parents if a>76 else {})
    for a in AGES:
        for field in ['gate','age','parent','receipt','initial','first','pilot','rule','fit','center',
                      'limit','entropy_on','entropy_off','changes','sha']:
            bad=deepcopy(train)
            n=label('sprint',a)
            x=bad[n]
            if field in ('first','initial'):
                x[field]=x[field][::-1]
            elif field=='changes':
                x[field]=[{'at':999999}]
            elif field=='sha':
                x[field]=train[label('plain',a)]['sha']
            else:
                x[field]='changed'
            reject(validate,bad,AGES,cfg,gate,parents)
    reject(validate,train,AGES,cfg,gate,{**parents,'price':parents['sprint']})
    print('prior control alignment and 120 corruptions passed')


if Path('sprintPrecision76.json').is_file():
    real_controls()
print('sprint panel tests passed')

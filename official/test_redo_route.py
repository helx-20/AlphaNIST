"""The rerun changes physical jobs, with identical scientific arms and paired definitions."""
from pathlib import Path
from copy import deepcopy
import json

import aim_panel as a
import focus_panel as f
import aim_effects as ae
import focus_effects as fe
from redo_names import PRIOR
import focus_live
from redo_source import parse


def reject(fun,*args):
    try:
        fun(*args)
    except AssertionError:
        return
    raise AssertionError('unexpected acceptance')


def test():
    assert a.ARMS==ae.METHODS and f.ARMS==fe.METHODS
    assert tuple(PRIOR.get(m,m) for m in f.NEW)==tuple(focus_live.ARMS)
    assert a.REF==('plain','baseredo','meanredo') and f.NEW[::2]==a.REF[1:]
    assert f.digest(f.HERE/f.RERUN)==f.REDO
    for q in (a,f):
        labels=set()
        for k in q.AGES:
            assert q.reference(k).name==('aim' if q is a else 'redo')+f'Point{k}.json'
            for m in q.ARMS:
                name=q.label(m,k)
                assert name not in labels
                labels.add(name)
                if m in PRIOR:
                    assert q.origin(m,k) is f.repeat
                    assert parse(name)==(72 if k<=76 else 76,m,k)
                    reject(parse,name.replace(m,PRIOR[m]))
                    reject(q.label,PRIOR[m],k)
                if m in a.REF:
                    assert a.label(m,k)==f.label(m,k)
        assert len(labels)==56
    old=json.loads((f.HERE/'focusPoint73.json').read_bytes())['training']
    good=old['f76focuspair73']['actions']
    f.check_stream(good)
    f.check_stream(old['f76riskmean73']['actions'])
    reject(f.check_stream,old['f76focusbase73']['actions'])
    changed=deepcopy(good)
    changed[1]['actions'][1]='x'*64
    f.check_stream(changed)
    for rank in (0,1):
        for key,j in [('seed',None),('before',20),('after',31),('actions',0),('update',None)]:
            d=deepcopy(good)
            if j is None:
                d[rank][key]=None
            else:
                d[rank][key][j]='0'*64
            reject(f.check_stream,d)
    print('PASS 112 routes, 24 shared controls, excluded first attempt, 10 mismatches, post-fork actions free')


if __name__=='__main__':
    test()

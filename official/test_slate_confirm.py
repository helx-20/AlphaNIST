"""Synthetic ties and incompatible screens. No evaluation outcomes from a held-out test."""
from copy import deepcopy
from pathlib import Path
import json

from slate_confirm import BASELINE,Trial,choose,protocol,tables,seed_pair,trial_map,host_log
from state_risk import digest


def reject(fn):
    try:
        fn()
    except (AssertionError,KeyError,ValueError):
        return
    raise AssertionError('accepted inconsistent plan')


def fake(base,w):
    spec=protocol(w)
    data=deepcopy(base)
    data.update(order=list(spec.SLATE),selection_only=True,baseline=BASELINE)
    data['training']={'ordinary':data['training']['ordinary']}
    m=data['evaluation']['models']
    data['evaluation']['models']=m={'ordinary':m['ordinary'],'start':m['start']}
    for k in spec.SLATE:
        a=data['training'][k]=deepcopy(data['training']['ordinary'])
        a['stem']=Trial(k,66,1000).stem
        m[k]=deepcopy(m['ordinary'])
        m[k]['success']+=1
        m[k]['by_task'][0]+=1
        data['paired'][k+'_minus_ordinary']=dict(won=9,lost=8,net=1,macro=dict(pp=100/20480))
    data['reports']={k:'a'*64 for k in data['training']}
    data['net']={k:1 for k in spec.SLATE}
    data['nomination']=spec.SLATE[0]
    return data


def test():
    f=Path(__file__).parent/'parallelStudy.json'
    assert digest(f)==BASELINE
    base=json.loads(f.read_text())
    assert seed_pair(2)==[74,76] and seed_pair(3)==[78,80]
    assert tables(4)==[2454000,2454100,2454200,2454300]
    for w in (4,5):
        spec=protocol(w)
        d=fake(base,w)
        plan=choose(d,base,w)
        t=trial_map(plan)
        assert plan['method']==spec.SLATE[0] and t['m2'].name==plan['method']
        assert list(t['c1'].seeds+t['m2'].seeds)==list(range(spec.SEEDS[0],spec.SEEDS[0]+4))
        reject(lambda:choose(dict(d,nomination=spec.SLATE[1]),base,w))
        reject(lambda:choose(dict(d,order=list(reversed(d['order']))),base,w))
        reject(lambda:choose(dict(d,baseline='b'*64),base,w))
        wrong=deepcopy(d)
        wrong['evaluation']['models']['ordinary']['record']='c'*64
        reject(lambda:choose(wrong,base,w))
        bad=deepcopy(d)
        bad['training'][plan['method']]['ranks'][1]['seed']=99
        reject(lambda:choose(bad,base,w))
        reject(lambda:choose(d,base,9-w))
    reject(lambda:host_log([],0,'m1','','','','',''))
    print('SLATE_CONFIRM_OK')


if __name__=='__main__':
    test()

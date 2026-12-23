"""Synthetic 3 by 3 results check orientation and provenance before GPU scoring."""
import copy
import numpy as np

from decay_data import manifest
from decay_score import compute
from decay_summary import ARMS,PAIRS,STAMP,check_files,matched


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted damaged report')


def test():
    plan=manifest()
    y={}
    train={}
    prefixes={}
    for i,s in enumerate(PAIRS):
        workers=[]
        for j in (0,1):
            workers.append(dict(seed=s+j,records=[f'{k}{s}_{j}' for k in ('history','long')],
                                before_first={'cut':1950},before_second={'cut':3550}))
        prefixes[s]=dict(plan=STAMP,first=s,methods=['history','long'],workers=workers)
        for z,k in enumerate(ARMS):
            name=k+str(s)
            a=np.ones((5,5,4096),dtype=np.int8)
            a[:,i,:12-(z+1)*(i+1)]=0
            y[name]=a
            ranks=[dict(seed=s+j,bank=s+j,initial=s+j,material=s+j,record=f'{name}_{j}') for j in (0,1)]
            train[name]=dict(model=name,report=plan['reports'].get(name),ranks=ranks,counts=dict(steps=plan['steps']))
    banks=[]
    for j,b in enumerate(plan['banks']):
        models={}
        for k,v in y.items():
            perf=v[j].sum(1)
            code=plan['reuse'][k]['record'] if j==0 and k in plan['reuse'] else f'{k}_{j}'
            models[k]=dict(record=code,sha=k,by_task=perf.tolist(),safety=(4096-perf).tolist(),
                           timeout=[0]*5,success=int(perf.sum()))
        banks.append(dict(b,models=models))
    slots=np.tile(np.arange(4096)//2,(5,5,1))
    score=dict(plan=STAMP,training=train,evaluations=banks,**compute(y,slots,100))
    check_files(plan,score,prefixes)
    assert '| +5 | +10 | +15 | +30 |' in matched(score)[0]
    for mutate in (
            lambda s: s['training']['long70']['ranks'][1].update(initial=4),
            lambda s: s['training']['history66'].update(report='x'),
            lambda s: s['evaluations'][2]['models']['ordinary66'].update(success=1),
            lambda s: s['counts']['history-ordinary']['by_task'].reverse(),
            lambda s: s['counts']['long-history']['by_bank'][2].reverse()):
        x=copy.deepcopy(score)
        mutate(x)
        reject(lambda:check_files(plan,x,prefixes))
    score['matched_direction']='history'
    reject(lambda:matched(score))
    print('DECAY_SUMMARY_OK')


if __name__=='__main__':
    test()

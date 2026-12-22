"""Compare the two completed training replicates on their common evaluation tables."""
import json
from pathlib import Path
import sys

import numpy as np
from five import TASKS
from search_outcomes import read,moves
from search_scoring import contrasts
from state_risk import digest

ORDER=('c1','m1','c2','m2')


def compare(outcomes,slots,*,draws=5000):
    assert set(outcomes)==set(ORDER)
    assert slots.ndim==3 and slots.shape[0]==4 and slots.shape[1]==5
    for a in outcomes.values():
        assert a.shape==slots.shape and np.isin(a,[0,1,2,3]).all()
    a,b,c,d=[(outcomes[k]==0).astype(float) for k in ORDER]
    values=dict(pair1=b-a,pair2=d-c,ordinary_2_minus_1=c-a,method_2_minus_1=d-b,
                change_in_gap=((d-c)-(b-a))/2)
    report=contrasts(np.stack(list(values.values()),-1),slots,list(values),reps=draws)
    for key,result in report['change_in_gap'].items():
        result['pp']*=2
        result['interval']=[2*v for v in result['interval']]
        for left,right in [('pair2','pair1'),('method_2_minus_1','ordinary_2_minus_1')]:
            delta=report[left][key]['pp']-report[right][key]['pp']
            assert abs(delta-result['pp'])<1.e-10
    pairs={}
    for name,j,k in [('ordinary','c1','c2'),('method','m1','m2')]:
        u,v=outcomes[j],outcomes[k]
        change=moves(u,v)
        assert abs(change['net']*100/u.size-report[name+'_2_minus_1']['macro']['pp'])<1.e-10
        M=np.asarray(change['matrix'])
        assert M.sum()==slots.size
        same=int(M[1:,1:].sum())
        pairs[name]=dict(**change,both_failed=same,failed_either=int(M.sum()-M[0,0]),
                         by_task={task:moves(u[:,i],v[:,i]) for i,task in enumerate(TASKS)})
    return dict(trials=slots.size,contrasts=report,transitions=pairs)


def run(root,source):
    r=json.loads(source.read_text())
    p=r['plan']
    parent=root/'search45'/f"wave{p['wave']}"
    assert digest(parent/'choice.json')==r['lock']
    assert r['tasks']==list(TASKS) and len(p['first_seeds'])==2
    assert len(r['evaluations'])==4
    assert [v['seed'] for v in r['evaluations']]==p['evaluation_seeds']
    outcomes={}
    slots=None
    for label in ORDER:
        arm=r['training'][label]
        first=p['first_seeds'][int(label[1])-1]
        assert [a['seed'] for a in arm['ranks']]==[first,first+1]
        assert arm['updates']==p['updates'] and arm['solver_faults']==0
        assert all(s['models'][label]['sha']==arm['model']['sha'] for s in r['evaluations'])
        rows=[read(parent/str(z['seed']),label,z,label) for z in r['evaluations']]
        a,_,key=map(np.stack,zip(*rows,strict=True))
        if slots is None:
            slots=key
        assert np.array_equal(key,slots)
        outcomes[label]=a
        ref=r['result']['models'][label]
        assert int((a==0).sum())==ref['success']
        assert (a==0).sum((0,2)).tolist()==ref['by_task']
    report=compare(outcomes,slots)
    for key in ('pair1','pair2'):
        assert r['result']['contrasts'][key]==report['contrasts'][key]
    assert report['trials']==r['result']['trials_per_model']==81920
    return dict(source=digest(source),lock=r['lock'],first_seeds=p['first_seeds'],
                tasks=r['tasks'],method=p['method'],**report)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),allow_nan=False,indent=2))

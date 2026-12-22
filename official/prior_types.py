"""Start-type sensitivity on the already opened development table, group 8."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from parallel_report import compact
from prior_factorial import INPUT
from start_groups import TAGS, TASKS, training, validation
from state_risk import digest


FILES={**INPUT,'revisitOriginal':'42418ad5d6a1e73b11c7dc252adc5fda278e11e25bd9f89dce4e73d588b8c976',
       'revisitParallel':'2e71d8010ca06065442ea24dc85cf6ec23a4e8abd3c491277681a0bbdaad012b'}


def sensitivity(control,method):
    """Only use ordinary endpoints from the screening host for the reference mean."""
    limits=np.asarray([row['done'] for row in method['by_tag']])
    assert limits.shape==(7,) and (limits>0).all() and limits.sum()==20480
    def counts(r):
        rows=r['by_tag']
        assert np.array_equal([z['done'] for z in rows],limits)
        v=np.array([z['failed'] for z in rows])
        assert v.sum()==r['all']['failed'] and ((0<=v)&(v<=limits)).all()
        return v
    ctrl=np.stack([counts(control[k]) for k in ('ordinary','c70','c72')])
    m=counts(method)
    def detail(diff):
        return dict(net=diff.tolist(),sum=float(diff.sum()),pp=100.*diff.sum()/limits.sum())
    return dict(denominators=limits.tolist(),ordinary=ctrl.tolist(),cellvar=m.tolist(),
                matched=detail(ctrl[0]-m),other_two=detail(ctrl[1:].mean(0)-m),
                all_three=detail(ctrl.mean(0)-m))


def run(root):
    def get(k):
        f=Path(__file__).with_name(k+'.json')
        assert digest(f)==FILES[k]
        return json.loads(f.read_bytes())
    main=get('priorStudy')
    hist=get('historyScreen')
    ev=main['evaluation']
    names=['ordinary','history',*main['order']]
    tr={}
    models={}
    for name in names:
        ref=hist if name=='history' else main
        key=ref['training'][name]['stem']
        path=Path(key+'.json')
        d=json.loads(path.read_bytes())
        if name=='history':
            assert d==ref['training'][name]
        else:
            assert digest(path)==ref['reports'][name] and compact(d)==ref['training'][name]
        assert compact(d)['ranks']==main['training']['ordinary']['ranks']
        assert d['model']['sha']==ref['evaluation']['models'][name]['sha']
        tr[name]=training(root/'target20',d)
        models[name]=(key+'-54000',ref['evaluation']['models'][name])
    scores=validation(root/'validation8741',models)
    pool={}
    for host,folder,seeds in [('Original',root/'revisit53',(66,70,72)),
                              ('Parallel',root/'transport50/review/revisit53',(66,74,76,78,80,82,84))]:
        data=get('revisit'+host)['evaluation']
        assert data['bank']==ev['bank'] and data['initial']==ev['initial'] and data['seed']==8741
        controls={}
        for s in seeds:
            k='ordinary' if s==66 else f'c{s}'
            controls[k]=(f'SearchOrdinaryS{s}U1000', data['models'][k])
        pool[host]=validation(folder,controls)
    assert pool['Original']['ordinary']==scores['ordinary']
    v=sensitivity(pool['Original'],scores['cellvar'])
    assert v['matched']['sum']==main['net']['cellvar']
    return dict(inputs=FILES,diagnostic_only=True,tasks=TASKS,tags=TAGS,comparison=v,
                control_runs=pool,training=tr,validation=scores)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

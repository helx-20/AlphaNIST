from copy import deepcopy
from unittest.mock import patch

import numpy as np

import familiar_summary as page
from familiar_data import manifest
from familiar_score import compute
from test_familiar import reject


def test():
    plan=manifest()
    banks=plan['catalogs']
    other=dict(plan=plan['matched'],tasks=list(range(5)),training={})
    slots=np.broadcast_to(np.arange(4096)//128,(6,5,4096))
    trials={}
    train={}
    rng=np.random.default_rng(299)
    for i,k in enumerate(plan['stems']):
        q=rng.integers(0,2048,slots.shape)>i+3
        trials[k]=q
        s=int(k[-2:])
        w=[dict(bank=b['source'],worker=b['worker'],visited=8192,min_steps=1) for b in banks if b['pair']==s]
        a=dict(report='r'+k,model='m'+k,log='l'+k)
        train[k]=dict(steps=plan['steps'],exposure=w,**a)
        other['training'][k]=dict(counts=dict(steps=plan['steps']),**a)
    reports=[]
    for i,b in enumerate(banks):
        models={}
        for k,y in trials.items():
            z=y[i].sum(1)
            models[k]=dict(sha=train[k]['model'],record=str(i)+k,success=int(z.sum()),
                           by_task=z.tolist(),safety=(4096-z).tolist(),timeout=[0]*5)
        reports.append(dict(slots=[32]*5,seed=b['seed'],bank=b['bank'],models=models,checks={k:1 for k in models}))
    score=dict(plan=page.STAMP,training=train,tasks=other['tasks'],evaluations=reports,
               **compute(trials,slots))
    page.verify(plan,score,other)
    with patch.object(page,'read',side_effect=[(plan,page.STAMP),(score,None),(other,None)]):
        doc=page.render()
        assert '1,105,920' in doc and '960 个' in doc and 'nan' not in doc
    for damaged in (
            lambda r:r['training']['history70']['exposure'][0].update(worker=71),
            lambda r:r['evaluations'][0].update(slots=[3000]*5),
            lambda r:r['training']['long72'].update(model='wrong'),
            lambda r:r['scores']['ordinary']['success'][4].reverse(),
            lambda r:r['contrasts']['long-history']['gap'].update(pp=1.5),
            lambda r:r['contrasts']['long-ordinary']['by_bank_pp'].reverse(),
            lambda r:r['evaluations'][4]['models']['ordinary66'].update(record='0ordinary66')):
        q=deepcopy(score)
        damaged(q)
        reject(lambda:page.verify(plan,q,other))
    print('FAMILIAR_SUMMARY_OK')


if __name__=='__main__':
    test()

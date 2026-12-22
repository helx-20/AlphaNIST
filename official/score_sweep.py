"""Choose launch scales before training using available positions alone."""
from pathlib import Path
import json
import sys
import numpy as np

from score_capacity import RANK,WARM,estimate
from state_risk import digest,load


BASE='0e57d60fb3376c46e6896984b8e02b6fe2764eccaeedf6ee9009cfa36ddb973d'
FACTORS=(10,9,8,7,6,5,4,3)


def compare(task,age,scores,base):
    trials=[]
    for i in FACTORS:
        scales=np.round(np.asarray(base,dtype=float)*i/10,7)
        record=estimate(task,age,scores,scales)
        counts=np.sum([v['by_issued_fan'] for v in record['by_task'].values()],axis=0)
        usage=record['totals']['issued']/record['totals']['capacity']
        assert int(counts@np.arange(8))==record['totals']['issued']
        trials.append(dict(factor=i/10,scales=scales.tolist(),distribution=counts.tolist(),
                           utilization=usage,**record['totals']))
    assert all(x['issued']<=y['issued'] for x,y in zip(trials,trials[1:]))
    chosen=next(t for t in trials if t['utilization']>=.95)
    return dict(trials=trials,chosen=chosen)


def run(root):
    src=Path(__file__).with_name('scoreCapacity53.json')
    assert digest(src)==BASE
    old=json.loads(src.read_text())
    path=root/'balanced20/rank53/rank.pt'
    assert old['source']==digest(path)==RANK and old['warmup']==WARM
    d=load(path)
    x=d['rows'][WARM:].numpy()
    task=d['cells'].numpy()[x[:,:,1].astype(int)]%5
    rec=compare(task,x[:,:,2],x[:,:,-1],old['scales'])
    assert all(rec['trials'][0][k]==v for k,v in old['totals'].items())
    assert rec['chosen']['factor']==.5 and rec['chosen']['issued']==17740
    return dict(baseline=BASE,source=RANK,ticks=len(x),**rec)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))

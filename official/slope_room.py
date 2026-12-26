"""Replay the original evaluation files, and cross-check the reference bootstrap."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from proposal_cross import read,replay,primary,counts,labels,ARMS,fx,sp,GROUPS,match,STAMP
from proposal_cross_stats import with_draw_metadata
from slope_room_stats import measure,AGES

PINS={'fixedFull80.json':'68acb54b199055ec3e7dab866b9f95578c17389efc387a16d1fe8733a6c956e6',
      'fixedCross80.json':'22fd868ea80408dbfe8af3176da6c1d1eefcf151a1728d07473dc05377977460'}


def run(root,folder):
    torch.set_num_threads(2)
    pins={}
    d,f,c=[read(folder/(k+'.json'),pins) for k in ('sprintFull80','fixedFull80','fixedCross80')]
    assert all(pins[k]==v for k,v in PINS.items())
    assert c['manifest']==STAMP and c['ages']==list(AGES)
    assert c['labels']==[labels(a) for a in AGES] and c['statistics']['arms']==list(ARMS)
    assert c['files']['sprintFull80.json']==pins['sprintFull80.json']
    assert c['files']['fixedFull80.json']==pins['fixedFull80.json']
    primary(c['statistics'],d,f)
    old,s=replay(sp,d,root)
    new,t=replay(fx,f,root)
    assert np.array_equal(s,t) and fx.paired(new,AGES)==f['pairs']
    x=np.stack([np.stack([(old if j<2 else new)[m,a]['clean'] for j,m in enumerate(GROUPS)],-1)
                for a in AGES],-2)
    assert np.array_equal(x.sum(axis=(0,1,2)),counts(d,f))
    r,control,cross=measure(x,s)
    match(with_draw_metadata(control),f['stats'])
    match(cross,{k:c['statistics'][k] for k in cross})
    for key in ('seed','reps','clusters','counts'):
        assert r[key]==c['statistics'][key]
    return dict(files=pins,arms=list(ARMS),statistics=r)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=1,allow_nan=False))

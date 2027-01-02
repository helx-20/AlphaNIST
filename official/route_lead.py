"""Development only. Each episode contributes once to each row, no action changes."""
import sys,json
from pathlib import Path
import numpy as np
from bridge_read import load_verified,switches
from bridge_rules import DEV,digest,STAGE,location,RISK,ORIGINAL

def lead(y,first,length):
    assert first.shape==length.shape==y.shape
    assert np.all((first>=0)&(first<=length))
    ahead=length-first
    seen=first>0
    masks=[~seen,seen&(ahead==0),seen&(ahead>0)&(ahead<=3),seen&(ahead>=4)]
    assert np.all(np.sum(masks,0)==1)
    return [np.bincount(y[m],minlength=3).tolist() for m in masks]


def run(root,cards):
    path=root/STAGE/'grid.json'
    g=json.loads(path.read_bytes())
    assert g['old']==ORIGINAL and g['risk']==RISK and g['dev']==list(DEV)
    data=[]
    for seed,card in zip(DEV,cards,strict=True):
        p=location(root,'base','old',seed,card)
        row,x=load_verified(root,'base','old',seed,card)
        length=np.concatenate([t['length'] for t in json.loads((p/'trials.json').read_bytes())['trials']])
        assert len(length)==20480
        data.append((row,x,length,digest(p/'proof.json')))
    score,labels,length=(np.concatenate(v) for v in ([x['scores'] for _,x,_,_ in data],
                                                   [x['y'] for _,x,_,_ in data],[l for _,_,l,_ in data]))
    table=[]
    for level in g['levels']+[.24924233555793762]:
        pick=score>level
        _,tape=switches(score,pick,length,'step',level)
        first=tape['first_new']
        assert np.array_equal((first>0),tape['new']>0)
        table.append(dict(level=level,rows=int(pick.sum()),matrix=lead(labels,first,length)))
    return dict(sha=digest(path),risk=RISK,base=ORIGINAL,rows=len(score),trials=len(labels),
                labels=np.bincount(labels,minlength=3).tolist(),cards=cards,
                keys=[row['initial'] for row,_,_,_ in data],proof=[z[-1] for z in data],table=table)

if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2:]),sort_keys=True,allow_nan=False))
